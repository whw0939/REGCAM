# REGCAM

REGCAM detects vulnerable functions by representing code as AST-guided candidate regions. It learns region representations using contrastive pretraining and diff-derived weak relevance supervision, and combines predicted regional evidence for function-level classification.

## Contents

```text
src/regcam/                 Preprocessing, data loading, model and training
scripts/prepare/            Joern export, Word2Vec and sample preparation
scripts/smoke_test.sh       Short training and evaluation run
rq2_variants/               Controlled granularity comparisons
data/sample/                C functions, Joern JSON and line annotations
checkpoints/word2vec/sample/  Sample word vectors
configs/                    Experiment configuration examples
tests/                      Core behavior and interface tests
docs/dataset_format.md      Input and cache format
```

## Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate regcam
```

The full preprocessing workflow uses [Joern](https://joern.io/) to extract ASTs from source functions. The included sample already contains Joern JSON files.

## Data preparation

Prepare the sample cache:

```bash
bash scripts/prepare/prepare_sample_data.sh
```

For a custom dataset, each `.c` file should contain one function and have a matching Joern JSON file. The default filename label format is `<id>_<label>.c`, with `1` indicating vulnerability and `0` otherwise. Vulnerability-line annotations are supplied separately as JSON. See [dataset format](docs/dataset_format.md).

With pre-exported AST JSON and Word2Vec vectors, run:

```bash
python src/regcam/data_preprocessing.py \
  --c_dir data/raw/example/c \
  --js_dir data/raw/example/joern_json \
  --vul_lines data/raw/example/vulnerable_lines.json \
  --w2v_path checkpoints/word2vec/sample/sample_wordvectors.kv \
  --dataset_name example \
  --output_dir data/processed \
  --label_mode filename
```

The preprocessor writes a sharded cache containing `meta.pt`, `manifest.json`, and `shard_*.pt`. All candidate regions are retained by default (`--max_saved_regions 0`). A positive cap uses an ordered, label-independent selection.

## Training and evaluation

Train the pretraining and classification stages in one run:

```bash
python src/regcam/main.py \
  --data_path data/processed/example \
  --batch_size 16 \
  --max_epochs 50 \
  --num_workers 2 \
  --seed 42
```

To use a GPU, add `--gpus 0`; for CPU execution, add `--cpu`. The regional pretraining stage uses diff-derived weak scores for sampling and supervision. Classification, validation, and testing use the saved candidate regions and the model's predicted relevance weights; the true regional weak scores are not part of the classification batch.

Pretraining selects the checkpoint with the lowest validation loss. Function-level classification selects the checkpoint with the highest validation F1 and evaluates it on the test set. The classifier uses BCEWithLogitsLoss.

For datasets with official train/validation/test partitions, prepare a sharded cache under each split directory and add `--official_split`. For datasets without official partitions, the data module applies an 80/10/10 split according to the specified seed. Use the same split indices when comparing different approaches.

To run a short sample training check after preparing the cache:

```bash
bash scripts/smoke_test.sh --cpu
```

## Model

The AST encoder processes the function graph, while the semantic encoder processes the code-line sequence. Candidate-region representations are obtained by pooling within each region and fusing structural and semantic features. Regional pretraining combines contrastive learning of fused region representations with regression to weak relevance scores. At the classification stage, predicted regional relevance is used to aggregate evidence into a function representation.

## Granularity comparison

The `rq2_variants/` directory contains the controlled function-level and line-level variants and source references for slice-style baselines. The comparative results are reported in the paper.

## Datasets

The experiments use [FFmpeg+Qemu](https://sites.google.com/view/devign/home), [DiverseVul](https://github.com/wagner-group/diversevul), and [PrimeVul](https://github.com/DLVulDet/PrimeVul). Download the original datasets from their published sources. Full datasets and trained model checkpoints are not included in this repository.
