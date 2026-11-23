# Dataset format

## Inputs

Each source sample is stored in one C file with a matching Joern JSON file. The JSON must include `ast_nodes` and `ast_edges`. Filename labels follow `<id>_<label>.c`, where label `1` means vulnerable and `0` means non-vulnerable.

Vulnerable-line supervision is a JSON map of filenames or stems to positive line numbers:

```json
{
  "12345_1.c": [12, 15, 16],
  "12346_0.c": []
}
```

The code encoder uses a gensim KeyedVectors model; the vector size must match the model input dimension (128 in the supplied configuration).

## Preprocessing

The preprocessor filters Joern wrapper nodes, builds AST-guided regions in source order, and extracts the code lines and AST nodes associated with each region. Region preservation is independent of weak labels. Diff-derived line annotations are used to assign weak relevance scores after region selection.

A processed dataset consists of:

```text
data/processed/example/
  meta.pt
  manifest.json
  shard_00000.pt
  ...
```

For the official split setting, prepare each split separately:

```text
data/processed/example/
  train/
  valid/
  test/
```

Use `--official_split` when training on such a cache. For datasets without a fixed split, the data module creates disjoint train/validation/test indices from one cache.

## Region supervision

Diff-derived relevance is used during regional pretraining. It does not determine region boundaries or which regions are stored. Function-level targets remain available to the classification loss.
