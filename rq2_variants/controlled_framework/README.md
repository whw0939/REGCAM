# RQ2 Controlled Function/Line Framework

This directory contains the controlled function-level and line-level variants used for the RQ2 granularity study.

The main REGCAM region-level implementation remains in:

```text
src/regcam/
```

This controlled framework is intentionally kept close to the main REGCAM implementation. The model and training logic are aligned with `src/regcam/model.py` and `src/regcam/training.py`. The only substantive change is the data-loading layer, which constructs alternative learning units:

```text
function  one pseudo-unit per function
line      one unit per source line
```

The region-level REGCAM result in Table IV should be reproduced with `src/regcam/`, not this controlled framework.

---

## Files

```text
data_preprocessing.py   Same AST-region preprocessing as src/regcam, with extra line metadata
                        needed by the line-level variant.
data_loading.py         Builds function or line units from the shared sharded cache.
model.py                Aligned with src/regcam/model.py.
training.py             Aligned with src/regcam/training.py.
main.py                 Entry point for function/line controlled variants.
```

---

## Data format

The preprocessing output is the same sharded cache format used by REGCAM:

```text
data/processed/<dataset_name>/
├── meta.pt
├── manifest.json
├── shard_00000.pt
├── shard_00001.pt
└── ...
```

For official train/validation/test splits:

```text
data/processed/<dataset_name>/
├── train/
├── valid/
└── test/
```

`data_preprocessing.py` follows the same AST-based candidate-region construction as the main REGCAM preprocessing. It additionally stores:

```text
node_line_numbers   1-based source line number for each normalized AST node
vul_lines           1-based vulnerable-line labels for line-level supervision
```

These extra fields are used only by the line-level controlled variant.

---

## Preprocessing

```bash
python rq2_variants/controlled_framework/data_preprocessing.py \
  --c_dir /path/to/c \
  --js_dir /path/to/joern_json \
  --vul_lines /path/to/vulnerable_lines.json \
  --w2v_path /path/to/word2vec.wordvectors \
  --dataset_name <dataset_name> \
  --output_dir data/processed \
  --shard_size 512 \
  --label_mode filename \
  --overwrite
```

The Word2Vec path should point to the main gensim KeyedVectors file, not the companion `.vectors.npy` file.

---

## Function-level variant

```bash
python rq2_variants/controlled_framework/main.py \
  --granularity function \
  --data_path data/processed/<dataset_name> \
  --batch_size 16 \
  --contrast_val_batch_size 8 \
  --eval_batch_size 8 \
  --max_epochs 50 \
  --contrast_epochs 50 \
  --cls_epochs 50 \
  --num_workers 2 \
  --gpus 0
```

Function granularity always uses one unit per function.

---

## Line-level variant

```bash
python rq2_variants/controlled_framework/main.py \
  --granularity line \
  --data_path data/processed/<dataset_name> \
  --batch_size 16 \
  --contrast_val_batch_size 8 \
  --eval_batch_size 8 \
  --max_epochs 50 \
  --contrast_epochs 50 \
  --cls_epochs 50 \
  --num_pretrain_units 5 \
  --num_workers 2 \
  --gpus 0
```

`--num_pretrain_units` controls the number of line units sampled per function during pretraining. Classification, validation, and testing use all line units of each function.

For official split datasets such as PrimeVul, add:

```bash
--official_split
```

---

## Checkpoint selection

As in the main REGCAM implementation, reported results should use the checkpoint selected by validation F1 and report the corresponding test-set metrics.
