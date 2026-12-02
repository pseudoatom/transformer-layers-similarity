# Transformer Layers as Painters

A research framework for investigating representation similarity, attention patterns and functional behavior across transformer layers.

Inspired by [Transformer Layers as Painters](https://arxiv.org/abs/2407.09298), this project explores how internal representations evolve throughout transformer architectures, how these patterns vary across models and tasks, and how supervised fine-tuning and layer interventions affect them.

The framework provides a Python API, interactive Jupyter notebooks, command-line tools and a visualization application for conducting and analyzing reproducible experiments.

## Features

- Layer-wise representation similarity using cosine similarity, centered cosine and linear CKA.
- Attention-head analysis using Jensen–Shannon divergence and pre-projection head representations.
- Benchmark evaluation across language modeling, commonsense reasoning, scientific reasoning and mathematical reasoning tasks.
- Pretrained and fine-tuned BERT representation analysis on GLUE.
- Correctness-conditioned representation comparisons.
- Cross-task difference maps and matrix correlations.
- Automatic identification of contiguous similarity clusters.
- Frozen transformer layer skipping and reordering.
- Dataset diagnostics and GPU memory measurements.
- Interactive visualization through Layer Atlas.
- Reproducible experiment configurations and structured result exports.

<!-- ## Installation

Clone the repository:

```bash
git clone https://github.com/pseudoatom/transformer-layers-similarity.git
cd transformer-layers-similarity
```

Create and activate a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install PyTorch using the instructions appropriate for your operating system and CUDA environment at [pytorch.org](https://pytorch.org/get-started/locally/).

Install the remaining dependencies:

```bash
python -m pip install -r requirements-research.txt
python -m pip install ipykernel nbformat
```

A CUDA-compatible GPU is recommended for model inference and fine-tuning. Smaller experiments can also run on CPU.

Model weights and benchmark datasets are downloaded when first requested. Some checkpoints may require authentication or acceptance of their associated licenses (like Hugging Face). -->

## Getting started

The easiest way to use the framework is through the interactive research notebook:

[Interactive research notebook](notebooks/01_research_pipeline.ipynb)

The notebook provides examples for configuring experiments, visualizing results and comparing saved representations.

### Python API

Experiments can also be executed directly from Python:

```python
from pipeline.api import run_similarity, show_results

result = run_similarity(
    model_id="EleutherAI/pythia-410m",
    task="lambada",
    method="mean_pool_cosine",
    samples=100,
)

show_results(result)
```

Each experiment returns a `pathlib.Path` pointing to its result directory.

By default, results are written to a new timestamped directory under `results/notebook/`. An explicit output directory can also be provided:

```python
result = run_similarity(
    task="hellaswag",
    method="linear_cka",
    samples=100,
    output_dir="results/hellaswag_cka",
)
```

Existing experiment directories are protected against accidental overwrites.

All public functions provide named parameters, type annotations, default values and documentation. Use your editor's signature help or Python's built-in `help()` function to inspect the available options.

```python
help(run_similarity)
```

## Benchmark datasets

### Decoder benchmarks

| Dataset | Task |
|---|---|
| LAMBADA | Context-dependent word prediction |
| HellaSwag | Commonsense sentence completion |
| WinoGrande | Pronoun and coreference resolution |
| ARC-Challenge | Multiple-choice science questions |
| GSM8K | Mathematical word problems |

### Encoder benchmarks

The encoder pipeline supports the following GLUE tasks:

| Task | Description |
|---|---|
| CoLA | Linguistic acceptability |
| MRPC | Paraphrase identification |
| QNLI | Question-based natural language inference |
| RTE | Textual entailment |
| SST-2 | Sentiment classification |
| STS-B | Semantic textual similarity |
| WNLI | Coreference-related textual entailment |

Fixed benchmark samples are defined in `benchmarks/samples.json`.

Use `sample_mode="fixed"` for reproducible comparisons or `sample_mode="first"` to select the first examples from a dataset.

The requested sample count is capped by the number of available examples.

## Similarity methods

### Layer representations

| Method | Description |
|---|---|
| `flatten_cosine` | Cosine similarity over flattened valid token representations |
| `mean_pool_cosine` | Cosine similarity between masked-mean token representations |
| `centered_cosine` | Cosine similarity after subtracting the dataset-level mean representation |
| `linear_cka` | Linear centered kernel alignment across pooled examples |

Flattened cosine retains token-level information, while mean pooling produces a single representation per example and layer.

Centered cosine removes the common mean representation across examples before measuring alignment.

Linear CKA compares representational structure across examples and is invariant to orthogonal transformations and isotropic scaling. The implementation uses the biased linear CKA estimator.

### Attention heads

| Method | Description |
|---|---|
| `js_divergence` | Jensen–Shannon divergence between attention probability distributions |
| `head_flatten_cosine` | Flattened cosine similarity between head-output representations |
| `head_mean_pool_cosine` | Mean-pooled cosine similarity between head outputs |
| `head_centered_cosine` | Dataset-centered cosine similarity between head outputs |
| `head_linear_cka` | Linear CKA between pooled head outputs |

Attention probability analysis examines how heads distribute attention across tokens.

Head-output analysis examines the contextual vectors produced by individual heads before the attention output projection.

These methods measure different properties and should be interpreted separately.

For cosine similarity and CKA, larger values indicate stronger similarity. For Jensen–Shannon divergence, smaller values indicate more similar distributions.

### Example: attention probability analysis

```python
heads = run_similarity(
    model_id="EleutherAI/pythia-410m",
    task="lambada",
    method="js_divergence",
    samples=100,
    max_queries=8,
    evaluate=False,
)

show_results(heads)
```

The `max_queries` parameter controls the number of sampled attention query positions. Set it to `0` to analyze all valid query positions.

FP32 inference is recommended for attention-head experiments.

## Models and architecture compatibility

The framework supports Hugging Face model checkpoints through its model-loading infrastructure.

The validated experimental workflows include:

| Model family | Analysis |
|---|---|
| Pythia / GPT-NeoX | Layer similarity, attention probabilities, head outputs, evaluation and layer interventions |
| Qwen2.5 | Layer similarity, benchmark evaluation and correctness-conditioned analysis |
| BERT | Encoder similarity, GLUE evaluation and supervised fine-tuning |

Additional architectures can be investigated through the model compatibility utilities. Model-specific attention methods require compatible extraction adapters.

The available memory, model architecture, numerical precision and sequence length determine which workloads can be executed.

## Benchmark evaluation

Evaluation can be enabled directly in a similarity experiment:

```python
result = run_similarity(
    model_id="Qwen/Qwen2.5-1.5B",
    task="arc_challenge",
    method="linear_cka",
    samples=100,
    evaluate=True,
)
```

The appropriate evaluation protocol is selected automatically.

| Benchmark | Evaluation protocol |
|---|---|
| LAMBADA | Exact target-token prediction and target perplexity |
| HellaSwag | Candidate continuation log likelihood |
| ARC-Challenge | Candidate continuation log likelihood |
| WinoGrande | Filled-blank suffix log likelihood |
| GSM8K | Greedy generation and numeric exact match |

Multiple-choice continuation tasks also report token-length-normalized accuracy where applicable.

These are explicit project evaluation protocols and should not be assumed to reproduce every setting of external benchmark implementations.

Use `evaluate=False` when only representations are required.

## BERT and supervised fine-tuning

The encoder pipeline supports pretrained and fine-tuned representation analysis using native sentence-pair tokenization.

```python
from pipeline.api import run_bert, show_results

bert = run_bert(
    task="sst2",
    samples=500,
    fine_tune=True,
    train_samples=2000,
    epochs=3,
    train_batch_size=8,
)

show_results(bert)
```

The pipeline produces pretrained and fine-tuned representation maps, signed difference maps, training statistics and validation metrics.

Fine-tuning uses the training split, while representation analysis and evaluation use the fixed validation sample.

For pretrained analysis without training:

```python
bert = run_bert(
    task="rte",
    samples=277,
    fine_tune=False,
)
```

Set `train_samples=0` to use the complete training split.

CLS-pooled representation maps exclude the initial embedding state because its lack of variation across inputs makes centered similarity metrics degenerate.

## Correctness-conditioned analysis

Compare the internal representation structure associated with correct and incorrect benchmark predictions.

```python
from pipeline.api import run_correctness, show_results

result = run_correctness(
    model_id="Qwen/Qwen2.5-1.5B",
    task="arc_challenge",
    samples=100,
    min_group=10,
)

show_results(result)
```

The pipeline evaluates the examples, constructs equally sized correctness groups and calculates similarity maps independently for each group.

If there are insufficient examples or the applicable performance threshold is not satisfied, the experiment records why the comparison was skipped.

Correctness-conditioned maps describe associations rather than causal explanations of model performance.

## Comparing experiments

Compare compatible similarity matrices without repeating model inference.

```python
from pipeline.api import compare, show_results

difference = compare(
    "results/experiment_a",
    "results/experiment_b",
)

show_results(difference)
```

The comparison calculates a signed difference matrix in the order `left - right`, together with numerical comparison statistics.

Relevant metadata is checked before comparison.

For compatible cross-metric comparisons, use:

```python
compare(
    "results/cosine_experiment",
    "results/cka_experiment",
    correlation_only=True,
)
```

## Matrix analysis and clustering

Existing similarity matrices can be loaded as NumPy arrays:

```python
from pipeline.api import load_matrix, summarize

matrix = load_matrix("results/experiment_a")

summary = summarize(
    "results/experiment_a",
    thresholds=(0.7, 0.8, 0.9),
)
```

The summary includes off-diagonal statistics and contiguous average-linkage clustering.

Reporting clusters across multiple thresholds helps characterize the sensitivity of the detected middle-layer region.

Paired experiments can be reviewed using:

```python
from pipeline.api import review_results

review = review_results("results/bert_experiment")
```

This supports pretrained-versus-fine-tuned and correctness-conditioned comparisons.

## Dataset diagnostics

Analyze token lengths, truncation rates and available label distributions without loading model weights.

```python
from pipeline.api import run_eda, show_results

diagnostics = run_eda(
    model_id="EleutherAI/pythia-410m",
    tasks=("lambada", "hellaswag", "arc_challenge",
           "gsm8k", "winogrande"),
    samples=500,
)

show_results(diagnostics)
```

These diagnostics help identify potential confounding factors when comparing datasets.

## Model compatibility

Inspect model dimensions and memory consumption for a specified inference workload:

```python
from pipeline.api import probe_model

probe_model(
    "Qwen/Qwen2.5-1.5B",
    max_length=128,
)
```

Memory measurements apply to the particular workload tested and do not guarantee that larger batches, longer sequences or attention-head extraction will fit.

## Layer interventions

Investigate model sensitivity to temporary changes in transformer block execution.

```python
from pipeline.api import run_interventions, show_results

result = run_interventions(
    task="lambada",
    samples=100,
    variants=("skip_middle", "reverse_middle"),
)

show_results(result)
```

The intervention pipeline evaluates frozen models without permanently changing their weights.

Layer skipping and reordering are currently implemented for supported GPT-NeoX architectures.

## Python API reference

| Function | Purpose |
|---|---|
| `run_similarity()` | Layer and attention-head similarity |
| `run_bert()` | Encoder analysis and fine-tuning |
| `run_correctness()` | Correctness-conditioned comparisons |
| `run_eda()` | Dataset diagnostics |
| `run_interventions()` | Layer skipping and reordering |
| `probe_model()` | Model compatibility and memory measurements |
| `compare()` | Saved-matrix comparisons |
| `summarize()` | Matrix statistics and clustering |
| `review_results()` | Paired experimental analysis |
| `show_results()` | Display saved figures and reports |
| `load_matrix()` | Load numerical similarity matrices |
| `read_report()` | Load saved JSON reports |
| `archive()` | Create portable result archives |

All functions are available from `pipeline.api`.

## Command-line interface

The framework also supports terminal execution for automated experiments and batch processing.

```bash
python -m pipeline.run_similarity \
    --model-id EleutherAI/pythia-410m \
    --task lambada \
    --method mean_pool_cosine \
    --samples 100 \
    --sample-mode fixed \
    --batch-size 1 \
    --max-length 512 \
    --dtype float32 \
    --device auto \
    --evaluate \
    --eval-context-field prompt \
    --eval-answer-field answer \
    --export-atlas \
    --output-dir results/lambada100
```

Additional command-line entry points:

```bash
python -m pipeline.run_similarity --help
python -m pipeline.glue --help
python -m pipeline.conditional --help
python -m pipeline.eda --help
python -m pipeline.run_interventions --help
python -m pipeline.model_probe --help
python -m pipeline.compare --help
python -m pipeline.research --help
```

The notebook and terminal interfaces share the same underlying implementation.

## Results and visualization

A typical similarity experiment produces:

```text
results/
└── experiment/
    ├── similarity.npy
    ├── similarity.json
    ├── heatmap.png
    ├── manifest.json
    ├── evaluation.json
    ├── evaluation_examples.json
    ├── layer_atlas.json
    └── request.json
```

Evaluation, export and request files are included when applicable to the selected execution interface and configuration.

| File | Description |
|---|---|
| `similarity.npy` | Numerical similarity matrix |
| `similarity.json` | Serialized matrix and metadata |
| `heatmap.png` | Rendered similarity heatmap |
| `manifest.json` | Experiment configuration |
| `evaluation.json` | Aggregate evaluation metrics |
| `evaluation_examples.json` | Individual predictions and correctness records |
| `layer_atlas.json` | Visualization application export |
| `request.json` | Python API request and execution metadata |

Saved results can be inspected without reloading model weights.

```python
from pipeline.api import show_results, read_report

show_results("results/experiment")
metrics = read_report("results/experiment", "evaluation.json")
```

### Layer Atlas

Layer Atlas provides an interactive interface for exploring similarity maps.

Start the application:

```bash
python app/server.py --port 18786 --db /tmp/layer-atlas-dev.sqlite3
```

Open http://127.0.0.1:18786 and import a generated `layer_atlas.json` file.

Existing compatible experiments can be exported using:

```bash
python -m pipeline.export results/experiment
```

Layer Atlas supports matrices containing up to 512 labels. For larger head matrices, disable Atlas export and use the numerical and image outputs directly.

## Project structure

```text
.
├── app/                  # Layer Atlas visualization application
├── benchmarks/           # Dataset loaders and fixed samples
├── notebooks/            # Interactive research notebooks
├── pipeline/
│   ├── api.py            # Public Python interface
│   ├── data.py           # Dataset integration
│   ├── models.py         # Model and tokenizer loading
│   ├── extraction.py     # Hidden-state extraction
│   ├── similarity.py     # Representation similarity metrics
│   ├── attention.py      # Attention probability analysis
│   ├── head_outputs.py   # Individual head representations
│   ├── evaluation.py     # Benchmark evaluation
│   ├── glue.py           # Encoder analysis and fine-tuning
│   ├── conditional.py    # Correctness-conditioned analysis
│   ├── compare.py        # Matrix comparisons
│   ├── research.py       # Statistics and clustering
│   ├── visualization.py  # Heatmap generation
│   └── export.py         # Layer Atlas exports
├── results/              # Generated experiment outputs
├── tests/                # Automated tests
└── requirements-research.txt
```

<!-- ## Testing

Run the available automated tests from the repository root:

```bash
python -m pytest -q tests/ app/tests/
```

The tests cover mathematical operations, representation extraction, evaluation, experiment integration, public API behavior and visualization exports.

Pretrained model execution and GPU-specific behavior should also be validated in the intended environment. -->

## Reproducibility

When reporting an experiment, record:

- Model identifier and resolved checkpoint revision.
- Dataset identifier, split and selected sample identities.
- Similarity method and representation pooling.
- Numerical precision and attention backend.
- Maximum sequence length and truncation statistics.
- Evaluation protocol and random seeds.
- Package versions and repository commit.

The framework records available experiment metadata alongside generated results.

Use fixed samples and consistent settings when comparing experiments. Missing checkpoint revisions or dataset versions should be treated as reproducibility limitations.

Result archives can be created without including large model checkpoints:

```python
from pipeline.api import archive

archive("results/experiment")
```

## Research considerations

Representation similarity measures structural alignment, not necessarily functional interchangeability.

Attention probabilities and attention-head outputs describe different aspects of transformer computation. High similarity at one level does not imply similarity at another.

Cross-task comparisons can be influenced by sequence length, prompt formatting, vocabulary and sample composition. Linear CKA is also sensitive to sample size.

Clustering boundaries and correctness-conditioned differences should be interpreted as exploratory results rather than universal architectural properties.

## References

- [Transformer Layers as Painters](https://arxiv.org/abs/2407.09298)
- [Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html)
- [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding](https://arxiv.org/abs/1804.07461)