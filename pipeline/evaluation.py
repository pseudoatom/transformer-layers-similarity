"""Zero-shot causal-LM scoring. Dataset schema is configured at the boundary."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from decimal import Decimal
import torch


@dataclass(frozen=True)
class ContinuationScore:
    log_likelihood: float
    n_tokens: int
    greedy_exact: bool


class TooLong(ValueError):
    """The complete context and continuation exceed the evaluation cap."""


def encode_pair(tokenizer, context: str, continuation: str, max_length: int):
    # Move boundary whitespace to continuation, then ensure the prefix is stable.
    if not isinstance(context, str) or not context.strip() or not isinstance(continuation, str) or not continuation.strip():
        raise ValueError('Context and continuation must be nonempty strings')
    if max_length < 2:
        raise ValueError('Evaluation max_length must be >= 2')
    prefix = context.rstrip()
    suffix = context[len(prefix):] + continuation
    if not suffix[0].isspace():
        suffix = ' ' + suffix
    p = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(prefix + suffix, add_special_tokens=False)
    if not p or ids[:len(p)] != p or len(ids) <= len(p):
        raise ValueError('Unstable tokenizer boundary or empty continuation; inspect context/target formatting')
    if len(ids) > max_length:
        raise TooLong(f'{len(ids)} tokens exceed evaluation cap {max_length}')
    return ids, len(p)


SUPPORTED_EVAL_TASKS = ("lambada", "hellaswag", "arc_challenge", "winogrande", "gsm8k")


@torch.inference_mode()
def score_continuation(bundle, context: str, continuation: str, max_length: int) -> ContinuationScore:
    if bundle.model_kind != 'causal_lm':
        raise ValueError('Continuation scoring requires a causal_lm model')
    ids, start = encode_pair(bundle.tokenizer, context, continuation, max_length)
    return score_encoded(bundle, ids, start)


@torch.inference_mode()
def score_encoded(bundle, ids, start):
    x = torch.tensor([ids], device=bundle.device, dtype=torch.long)
    # Position t predicts token t+1. Never score the context itself.
    logits = bundle.model(input_ids=x[:, :-1], attention_mask=torch.ones_like(x[:, :-1]),
                          use_cache=False, return_dict=True).logits[0, start-1:].float()
    targets = x[0, start:]
    if logits.shape[0] != targets.numel():
        raise ValueError('Unexpected causal LM logits shape')
    lp = logits.log_softmax(dim=-1).gather(1, targets[:, None]).squeeze(1)
    if not torch.isfinite(lp).all():
        raise ValueError('Non-finite continuation log probabilities')
    return ContinuationScore(float(lp.double().sum()), targets.numel(),
                             bool((logits.argmax(dim=-1) == targets).all()))


def _get(row, field):
    if not isinstance(row, Mapping) or field not in row:
        keys = list(row) if isinstance(row, Mapping) else type(row).__name__
        raise ValueError(f'Missing evaluation field {field!r}; available: {keys}')
    return row[field]


def _label_index(value, n):
    # Accept only explicitly zero-based integers/numeric strings. No implicit A/B conversion.
    if isinstance(value, bool) or not (isinstance(value, int) or isinstance(value, str) and value.isdecimal()):
        raise ValueError('Multiple-choice label must be a zero-based integer or digit string')
    i = int(value)
    if not 0 <= i < n:
        raise ValueError(f'Choice index {i} outside range [0, {n})')
    return i


def winogrande_pairs(prompt, choices):
    """Fill the blank, then score ONLY the unchanged right-hand suffix."""
    if not isinstance(prompt, str) or prompt.count('_') != 1:
        raise ValueError('WinoGrande prompt must have exactly one blank')
    left, right = prompt.split('_')
    if not right.strip():
        raise ValueError('WinoGrande requires a nonempty right-hand suffix')
    return [(left + option, right) for option in choices]


def encode_exact_pair(tokenizer, context, suffix, max_length):
    # Preserve the source sentence, including punctuation touching the blank.
    prefix = context.rstrip()
    suffix = context[len(prefix):] + suffix
    p = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(prefix + suffix, add_special_tokens=False)
    if not p or ids[:len(p)] != p or len(ids) <= len(p):
        raise ValueError('Unstable WinoGrande tokenizer boundary; inspect filled sentence')
    if len(ids) > max_length:
        raise TooLong(f'{len(ids)} tokens exceed evaluation cap {max_length}')
    return ids, len(p)


_NUMBER = re.compile(r'^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$')


def parse_numeric_answer(text):
    """Direct-answer protocol: first nonempty line, optional explicit answer prefix."""
    line = next((line.strip() for line in text.splitlines() if line.strip()), '')
    line = re.sub(r'^(?:####\s*|(?:the\s+)?answer\s*(?:is\s+|:\s*))', '', line, flags=re.I)
    line = line.strip().removesuffix('.').strip()
    if not _NUMBER.fullmatch(line):
        return None
    return Decimal(line.replace(',', ''))


@torch.inference_mode()
def generate_direct_answer(bundle, context, max_length, max_new_tokens):
    ids = bundle.tokenizer.encode(context, add_special_tokens=False)
    if not ids:
        raise ValueError('Empty GSM8K prompt')
    if len(ids) + max_new_tokens > max_length:
        raise TooLong('Prompt plus requested generation budget exceeds evaluation cap')
    x = torch.tensor([ids], device=bundle.device, dtype=torch.long)
    output = bundle.model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                   max_new_tokens=max_new_tokens, do_sample=False,
                                   num_beams=1, use_cache=False,
                                   return_dict_in_generate=False,
                                   pad_token_id=bundle.tokenizer.pad_token_id)
    if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] < len(ids) or not torch.equal(output[0,:len(ids)], x[0]):
        raise ValueError('Unexpected generated token sequence')
    return bundle.tokenizer.decode(output[0,len(ids):].tolist(), skip_special_tokens=True)


def evaluate(bundle, examples: Sequence, *, task: str, context_field: str,
             answer_field: str, choices_field: str = 'choices', max_length: int = 512,
             max_new_tokens: int = 32, include_examples: bool = False) -> dict:
    """Zero-shot scoring with explicit task protocols and optional per-example outcomes."""
    if task not in SUPPORTED_EVAL_TASKS:
        raise ValueError(f'Unsupported evaluation task: {task}')
    if bundle.model_kind != 'causal_lm':
        raise ValueError('Evaluation currently supports causal LMs only')
    if max_new_tokens < 1:
        raise ValueError('max_new_tokens must be positive')
    bundle.model.eval()
    correct = normalized_correct = evaluated = tokens = unparsed = 0
    total_ll = chance_sum = 0.0
    skipped, outcomes = [], []
    for i, row in enumerate(examples):
        context = _get(row, context_field)
        answer = _get(row, answer_field)
        outcome = {'sample_position': i, 'idx': row.get('idx'), 'status': 'evaluated'}
        try:
            if task == 'gsm8k':
                gold_num = parse_numeric_answer(answer)
                if gold_num is None:
                    raise ValueError(f'Unparseable GSM8K gold answer: {answer!r}')
                generated = generate_direct_answer(bundle, context, max_length, max_new_tokens)
                pred = parse_numeric_answer(generated)
                unparsed += pred is None
                hit = pred is not None and pred == gold_num
                outcome.update(correct=hit, prediction=str(pred) if pred is not None else None,
                               generated=generated, target=str(gold_num))
            elif task == 'lambada':
                score = score_continuation(bundle, context, answer, max_length)
                hit = score.greedy_exact
                tokens += score.n_tokens
                total_ll += score.log_likelihood
                outcome.update(correct=hit, target_tokens=score.n_tokens,
                               target_log_likelihood=score.log_likelihood)
            else:
                choices = _get(row, choices_field)
                if not isinstance(choices, (list, tuple)) or len(choices) < 2 or any(not isinstance(c,str) or not c.strip() for c in choices):
                    raise ValueError('Multiple-choice tasks require at least two nonempty choices')
                expected = {'hellaswag':4, 'winogrande':2}.get(task)
                if expected is not None and len(choices) != expected:
                    raise ValueError(f'{task} requires {expected} choices')
                gold = _label_index(answer, len(choices))
                if task == 'winogrande':
                    pairs = winogrande_pairs(context, choices)
                    encoded = [encode_exact_pair(bundle.tokenizer, p, s, max_length) for p,s in pairs]
                else:
                    encoded = [encode_pair(bundle.tokenizer, context, c, max_length) for c in choices]
                scores = [score_encoded(bundle, ids, start) for ids,start in encoded]
                pred = max(range(len(scores)), key=lambda j: scores[j].log_likelihood)
                norm_pred = max(range(len(scores)), key=lambda j: scores[j].log_likelihood / scores[j].n_tokens)
                hit = pred == gold
                normalized_correct += norm_pred == gold
                chance_sum += 1 / len(choices)
                outcome.update(correct=hit, normalized_correct=norm_pred == gold,
                               predicted_label=pred, normalized_predicted_label=norm_pred, gold_label=gold)
        except TooLong:
            skipped.append(i)
            outcomes.append({**outcome, 'status':'skipped_too_long', 'correct':None})
            continue
        evaluated += 1
        correct += hit
        outcomes.append(outcome)
    if evaluated == 0:
        raise ValueError('No examples evaluated; inspect context and evaluation length limit')
    report = {'task': task, 'n_requested': len(examples), 'n_evaluated': evaluated,
              'n_skipped_too_long': len(skipped), 'skipped_sample_indices': skipped,
              'context_field': context_field, 'answer_field': answer_field, 'max_length': max_length,
              'accuracy': correct / evaluated, 'n_correct': int(correct),
              'protocol': 'zero_shot_target_continuation_no_special_tokens'}
    if task == 'lambada':
        report.update(accuracy_definition='greedy exact target token sequence', target_tokens=tokens,
                      target_mean_nll=-total_ll / tokens, target_perplexity=math.exp(-total_ll / tokens))
    elif task == 'gsm8k':
        report.update(protocol='zero_shot_greedy_direct_numeric_first_line',
                      accuracy_definition='exact numeric match; unparseable predictions count as incorrect',
                      max_new_tokens=max_new_tokens, n_unparseable=unparsed)
    else:
        report.update(choices_field=choices_field, accuracy_definition='maximum summed continuation log likelihood',
                      token_normalized_accuracy=normalized_correct / evaluated,
                      n_token_normalized_correct=int(normalized_correct), chance_accuracy=chance_sum/evaluated)
        if task == 'winogrande':
            report.update(protocol='zero_shot_filled_blank_suffix_log_likelihood',
                          accuracy_definition='maximum summed right-hand suffix log likelihood')
    if include_examples:
        report['per_example'] = outcomes
    return report
