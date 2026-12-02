"""Small orchestration helpers; all inference still belongs to the existing CLIs."""
import hashlib
import importlib.metadata
import json
import platform
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

DECODER_TASKS = ("lambada", "hellaswag", "arc_challenge", "gsm8k", "winogrande")
LAYER_METHODS = ("flatten_cosine", "mean_pool_cosine", "centered_cosine", "linear_cka")
HEAD_METHODS = ("js_divergence", "head_flatten_cosine", "head_mean_pool_cosine", "head_centered_cosine", "head_linear_cka")
PACKAGES = ("transformers", "datasets", "accelerate", "huggingface-hub", "tokenizers",
            "safetensors", "numpy", "matplotlib", "sentencepiece", "protobuf", "pytest", "nbformat")


def decoder_args(model, task, method, output, *, samples=20, sample_mode="fixed",
                 device="auto", dtype="float32", batch_size=1, max_length=512, seed=0,
                 revision=None, evaluate=True, export_atlas=True, max_queries=8):
    if task not in DECODER_TASKS or method not in (*LAYER_METHODS,*HEAD_METHODS):
        raise ValueError("Unknown decoder task or metric; use pipeline.glue for GLUE")
    if min(samples,batch_size,max_length)<1 or sample_mode not in ("first","fixed"):
        raise ValueError("Invalid sample/batch/context configuration")
    if method in ("centered_cosine","linear_cka","head_centered_cosine","head_linear_cka") and samples<3:
        raise ValueError("Centered metrics need at least three examples")
    args=["--model-id",model,"--task",task,"--method",method,"--samples",samples,
          "--sample-mode",sample_mode,"--batch-size",batch_size,"--max-length",max_length,
          "--device",device,"--dtype",dtype,"--seed",seed,"--diagnose-lengths","--output-dir",output]
    if revision: args += ["--revision",revision]
    if method=="js_divergence": args += ["--max-queries",max_queries,"--head-chunk",32]
    if evaluate:
        args += ["--evaluate","--eval-context-field","prompt","--eval-answer-field",
                 "answer" if task in ("lambada","gsm8k") else "label"]
        if task not in ("lambada","gsm8k"): args += ["--eval-choices-field","choices"]
        if task=="gsm8k": args += ["--eval-max-new-tokens",32]
    if export_atlas: args.append("--export-atlas")
    return list(map(str,args))


def installed_versions():
    versions={}
    for pkg in ("torch",*PACKAGES,"ipykernel"):
        try: versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError: versions[pkg]=None
    return versions


def provenance(root):
    root=Path(root)
    def git(*args):
        try:
            r=subprocess.run(["git",*args],cwd=root,capture_output=True,text=True,check=True)
            return r.stdout.strip()
        except (OSError,subprocess.CalledProcessError): return None
    files=[root/"benchmarks"/"samples.json",*sorted((root/"pipeline").glob("*.py")),
           *sorted((root/"benchmarks").glob("*.py")),
           root/"notebooks"/"01_research_pipeline.ipynb",root/"requirements-research.txt",
           root/"requirements-research-lock.txt"]
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages=installed_versions(), git_commit=git("rev-parse","HEAD"),
                git_branch=git("branch","--show-current"), git_status=git("status","--porcelain"),
                source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in files if p.is_file()})


def launch(root, log_root, module, args):
    """Stream CLI output, retain command and log, fail rather than hide errors."""
    root=Path(root); log_root=Path(log_root); log_root.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,"-m",module,*map(str,args)]
    index=len(list(log_root.glob("*.json")))+1
    stem=f"{index:04d}_{module.replace('.','_')}"
    command_path=log_root/(stem+".json")
    if command_path.exists(): raise FileExistsError(command_path)
    record={"command":command,"cwd":str(root),"status":"started"}
    command_path.write_text(json.dumps(record,indent=2))
    print(shlex.join(command),flush=True)
    try:
        with (log_root/(stem+".log")).open("w",encoding="utf-8") as log:
            with subprocess.Popen(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,bufsize=1) as proc:
                for line in proc.stdout:
                    log.write(line); print(line,end="",flush=True)
                rc=proc.wait()
        record.update(status="passed" if rc==0 else "failed",returncode=rc)
        if rc: raise subprocess.CalledProcessError(rc,command)
    except BaseException:
        if record["status"]=="started": record["status"]="interrupted"
        raise
    finally:
        command_path.write_text(json.dumps(record,indent=2))


def archive_results(root, target):
    """Archive outputs without large checkpoints or model weights."""
    root=Path(root).resolve(); target=Path(target).resolve()
    if not root.is_dir() or target==root or root in target.parents:
        raise ValueError("Archive must be outside the results directory")
    if target.exists(): raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink(): continue
            rel=path.relative_to(root)
            if "checkpoint" in rel.parts or path.suffix in (".safetensors",".bin",".pt",".pth",".ckpt"): continue
            z.write(path,rel)
    return target
