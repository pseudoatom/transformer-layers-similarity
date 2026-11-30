"""Zero-shot causal-LM scoring. Dataset schema is configured at the boundary."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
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


@torch.inference_mode()
def score_continuation(bundle, context: str, continuation: str, max_length: int) -> ContinuationScore:
    if bundle.model_kind != 'causal_lm':
        raise ValueError('Continuation scoring requires a causal_lm model')
    ids, start = encode_pair(bundle.tokenizer, context, continuation, max_length)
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


def evaluate(bundle, examples: Sequence, *, task: str, context_field: str,
             answer_field: str, choices_field: str = 'choices', max_length: int = 512) -> dict:
    """LAMBADA target-token PPL/exact match or HellaSwag completion ranking.

    Over-length examples are skipped in their entirety and counted. Schema errors fail.
    HellaSwag reports raw and token-length-normalized accuracy (not harness acc_norm).
    """
    if task not in ('lambada', 'hellaswag'):
        raise ValueError('Evaluation currently supports lambada and hellaswag only')
    if bundle.model_kind != 'causal_lm':
        raise ValueError('Evaluation currently supports causal LMs only')
    bundle.model.eval()
    correct = normalized_correct = evaluated = tokens = 0
    total_ll = 0.0
    skipped = []
    for i, row in enumerate(examples):
        context = _get(row, context_field)
        answer = _get(row, answer_field)
        if task == 'lambada':
            candidates = [answer]
            gold = 0
        else:
            candidates = _get(row, choices_field)
            if not isinstance(candidates, (list, tuple)) or len(candidates) != 4 or any(not isinstance(c, str) or not c.strip() for c in candidates):
                raise ValueError('HellaSwag choices must contain four nonempty completion strings')
            gold = _label_index(answer, len(candidates))
        try:
            # Preflight all choices to avoid evaluating partial multiple-choice items.
            for choice in candidates:
                encode_pair(bundle.tokenizer, context, choice, max_length)
            scores = [score_continuation(bundle, context, c, max_length) for c in candidates]
        except TooLong:
            skipped.append(i)
            continue
        evaluated += 1
        if task == 'lambada':
            score = scores[0]
            correct += score.greedy_exact
            tokens += score.n_tokens
            total_ll += score.log_likelihood
        else:
            correct += max(range(len(scores)), key=lambda j: scores[j].log_likelihood) == gold
            normalized_correct += max(range(len(scores)), key=lambda j: scores[j].log_likelihood / scores[j].n_tokens) == gold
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
    else:
        report.update(choices_field=choices_field, accuracy_definition='maximum summed continuation log likelihood',
                      token_normalized_accuracy=normalized_correct / evaluated,
                      n_token_normalized_correct=int(normalized_correct))
    return report
