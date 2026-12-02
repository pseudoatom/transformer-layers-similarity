"""Offline research summaries, paired-map audits and contiguous layer clustering."""
import argparse
import json
from pathlib import Path

import numpy as np

from .compare import load_run
from .export import METHODS, REPAIR_TOL
from .result_io import write_json

POOLED_METHODS = ("mean_pool_cosine", "centered_cosine", "linear_cka")


def read_run(path):
    meta, matrix = load_run(path)
    metric = METHODS[meta["method"]][0]
    lower = -1 if metric in ("cosine", "centered_cosine") else 0
    diag = 0 if metric == "js_divergence" else 1
    if matrix.min() < lower - REPAIR_TOL or matrix.max() > 1 + REPAIR_TOL:
        raise ValueError("Matrix outside metric range")
    if not np.allclose(np.diag(matrix), diag, atol=REPAIR_TOL, rtol=0):
        raise ValueError("Unexpected matrix diagonal")
    return meta, matrix


def vector_stats(values):
    return dict(mean=float(values.mean()), std=float(values.std()),
                minimum=float(values.min()), maximum=float(values.max()))


def contiguous_clusters(matrix, threshold):
    """Greedy adjacent average-linkage on similarity (not row-profile distance).

    Merge the adjacent pair of clusters with greatest mean cross similarity,
    while that similarity meets threshold. Ties resolve leftmost. No forced
    middle cluster or fixed number of clusters; threshold is exploratory.
    """
    x = np.asarray(matrix, dtype=float)
    if (x.ndim != 2 or x.shape[0] != x.shape[1] or not len(x)
            or not np.isfinite(x).all() or not np.allclose(x, x.T)):
        raise ValueError("Expected finite symmetric square similarity matrix")
    if not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("Threshold must be between -1 and 1")
    groups = [[i] for i in range(len(x))]
    while len(groups) > 1:
        scores = [float(x[np.ix_(a, b)].mean()) for a, b in zip(groups, groups[1:])]
        k = int(np.argmax(scores))
        if scores[k] < threshold:
            break
        groups[k:k+2] = [groups[k] + groups[k+1]]
    return groups


def summarize_run(path, thresholds=(.7, .8, .9)):
    meta, x = read_run(path)
    labels = meta["labels"]
    report = dict(path=str(path), method=meta["method"], task=meta["task"],
                  model_id=meta["model_id"], n_examples=meta["n_examples"],
                  off_diagonal=vector_stats(x[np.triu_indices_from(x, 1)]),
                  revision=meta.get("resolved_revision"))
    head_run = meta["method"].startswith("head_") or meta["method"] == "js_divergence"
    if not head_run:
        # Layer boundary analysis excludes embedding state and preserves labels.
        start = int(labels[0] == "embeddings")
        block_labels = labels[start:]
        block_matrix = x[start:, start:]
        midpoint = (len(block_labels) - 1) // 2
        report["clustering_definition"] = "adjacent average-linkage; midpoint-containing cluster; embeddings excluded"
        report["clustering"] = []
        for threshold in thresholds:
            groups = contiguous_clusters(block_matrix, threshold)
            middle = next(g for g in groups if midpoint in g)
            sub = block_matrix[np.ix_(middle, middle)]
            report["clustering"].append(dict(
                threshold=threshold, clusters=[[block_labels[i] for i in g] for g in groups],
                middle_labels=[block_labels[i] for i in middle], middle_size=len(middle),
                middle_fraction=len(middle)/len(block_labels),
                middle_mean= float(sub[np.triu_indices_from(sub, 1)].mean()) if len(middle)>1 else None))
    else:
        report["clustering_note"] = "Layer middle-block analysis is not applicable to head matrices."
    return report


def paired_stats(x, y, labels):
    i,j = np.triu_indices_from(x,1)
    a,b = x[i,j], y[i,j]
    d = a-b
    delta = x-y
    order = np.argsort(-np.abs(d), kind="stable")[:5]
    row_change = (np.abs(delta).sum(1)-np.abs(np.diag(delta)))/(len(x)-1)
    return dict(left=vector_stats(a), right=vector_stats(b),
        mean_signed_difference=float(d.mean()), mean_absolute_difference=float(np.abs(d).mean()),
        max_absolute_difference=float(np.abs(d).max()),
        pearson_correlation=float(np.corrcoef(a,b)[0,1]) if a.std() and b.std() else None,
        largest_pairs=[dict(left=labels[i[k]], right=labels[j[k]], delta=float(d[k])) for k in order],
        per_layer_mean_absolute_change=dict(zip(labels,row_change.tolist())))


def review_pair(root, kind):
    """Review only explicitly supported within-experiment comparisons.

    Do not relax pipeline.compare's same-model and same-input safeguards.
    """
    root=Path(root)
    if kind not in ("bert", "conditional"):
        raise ValueError("Unsupported comparison kind")
    left,right=("finetuned","pretrained") if kind=="bert" else ("correct","incorrect")
    evaluation=json.loads((root/"evaluation.json").read_text())
    examples=json.loads((root/"evaluation_examples.json").read_text())
    report=dict(kind=kind, direction=f"{left} minus {right}", evaluation=evaluation,
                warnings=[], comparisons={})
    if kind=="bert":
        training=json.loads((root/"training.json").read_text())
        report["training"]={k:v for k,v in training.items() if k!="train_indices"}
        if training.get("train_split")!="train":
            raise ValueError("Unexpected training split")
        if len(examples)!=evaluation["n_evaluated"] or len({o["idx"] for o in examples})!=len(examples):
            raise ValueError("Evaluation count/identities mismatch")
        if "accuracy" in evaluation:
            accuracy=sum(o["prediction"]==o["label"] for o in examples)/len(examples)
            if not np.isclose(accuracy,evaluation["accuracy"]):
                raise ValueError("Evaluation accuracy does not match predictions")
    else:
        cond=json.loads((root/"conditional.json").read_text())
        if cond["status"]!="completed":
            raise ValueError("No completed conditional maps")
        report["conditional"]={k:v for k,v in cond.items() if k!="comparisons"}
        if cond["parent_evaluation"]!=evaluation:
            raise ValueError("Parent evaluation mismatch")
        field=cond["correctness_field"]
        by_id={o["idx"]:o for o in examples}
        if len(by_id)!=len(examples):
            raise ValueError("Duplicate evaluation identities")
        counts={key:sum(o["status"]=="evaluated" and o.get(field) is hit
                      for o in examples) for key,hit in [(left,True),(right,False)]}
        counts["excluded"]=len(examples)-sum(counts.values())
        if counts!=cond["counts"]:
            raise ValueError("Conditional outcome counts mismatch")
        evaluated=[o for o in examples if o["status"]=="evaluated"]
        if len(examples)!=evaluation["n_requested"] or len(evaluated)!=evaluation["n_evaluated"]:
            raise ValueError("Conditional evaluation coverage mismatch")
        if not evaluated or not np.isclose(sum(o["correct"] for o in evaluated)/len(evaluated),evaluation["accuracy"]):
            raise ValueError("Conditional raw accuracy differs from recorded outcomes")
        if "token_normalized_accuracy" in evaluation and not np.isclose(
            sum(o["normalized_correct"] for o in evaluated)/len(evaluated),evaluation["token_normalized_accuracy"]):
            raise ValueError("Conditional normalized accuracy differs from recorded outcomes")
    for method in POOLED_METHODS:
        left_path,right_path=root/left/method,root/right/method
        if not left_path.exists() and not right_path.exists():
            continue
        a,x=read_run(left_path); b,y=read_run(right_path)
        for key in ("labels","task","method","pooling","dtype","n_examples","max_length","sample_mode"):
            if a.get(key)!=b.get(key): raise ValueError(f"Incompatible {key}")
        if a["method"]!=method or a["task"]!=evaluation["task"]:
            raise ValueError("Wrong method or task")
        for meta in (a,b):
            ids=meta["sample_indices"]
            if len(ids)!=meta["n_examples"] or len(set(ids))!=len(ids):
                raise ValueError("Invalid sample identity list")
        if kind=="bert":
            if a["checkpoint_stage"]!="finetuned" or b["checkpoint_stage"]!="pretrained":
                raise ValueError("Unexpected BERT checkpoint stage")
            if a["source_model_id"]!=b["model_id"] or a.get("source_revision")!=b.get("resolved_revision"):
                raise ValueError("Pretrained checkpoint provenance differs")
            if a["sampling"]["split"]!="validation" or b["sampling"]["split"]!="validation":
                raise ValueError("Expected validation maps")
            if not a.get("input_sha256") or a["input_sha256"]!=b.get("input_sha256") or a["sample_indices"]!=b["sample_indices"]:
                raise ValueError("BERT validation inputs differ")
            if [o["idx"] for o in examples]!=a["sample_indices"]:
                raise ValueError("BERT evaluation and map sample identities differ")
            if not b.get("resolved_revision"):
                report["warnings"].append(f"{method}: exact source revision absent")
        else:
            if a["model_id"]!=b["model_id"] or a.get("resolved_revision")!=b.get("resolved_revision"):
                raise ValueError("Model/revision differs")
            if set(a["sample_indices"]) & set(b["sample_indices"]):
                raise ValueError("Overlapping outcome groups")
            for meta,group,hit in [(a,left,True),(b,right,False)]:
                if meta["condition"]!=group or meta["sample_indices"]!=cond["group_sample_indices"][group]:
                    raise ValueError("Group identity mismatch")
                if meta["parent_input_sha256"]!=cond["input_sha256"]:
                    raise ValueError("Parent input hash mismatch")
                if meta["n_examples"]!=cond["group_size"] or not all(by_id[i]["status"]=="evaluated" and by_id[i].get(field) is hit for i in meta["sample_indices"]):
                    raise ValueError("Group correctness mismatch")
            if not a.get("resolved_revision"):
                report["warnings"].append(f"{method}: exact source revision absent")
        saved=np.load(root/"difference"/method/"difference.npy",allow_pickle=False)
        if saved.shape!=x.shape or not np.allclose(saved,x-y,atol=1e-8,rtol=0):
            raise ValueError("Saved difference does not match declared direction")
        report["comparisons"][method]=paired_stats(x,y,a["labels"])
    if not report["comparisons"]:
        raise ValueError("No paired maps found")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    s=sub.add_parser("summary"); s.add_argument("run"); s.add_argument("--thresholds",nargs="+",type=float,default=[.7,.8,.9]); s.add_argument("--output")
    p=sub.add_parser("paired"); p.add_argument("root"); p.add_argument("--kind",required=True,choices=["bert","conditional"]); p.add_argument("--output")
    args=parser.parse_args()
    report=summarize_run(args.run,args.thresholds) if args.action=="summary" else review_pair(args.root,args.kind)
    if args.output:
        target=Path(args.output)
        if target.exists(): raise FileExistsError(target)
        target.parent.mkdir(parents=True,exist_ok=True)
        write_json(target,report)
        print(target)
    else:
        print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
