# RQ2 Granularity Variants

This directory documents the auxiliary materials used for the RQ2 granularity comparison.

The main REGCAM implementation is under `src/regcam/`. This directory contains controlled function-level and line-level variants and references for the slice-level comparisons in RQ2.

## Layout

```text
rq2_variants/
├── README.md
├── controlled_framework/
│   ├── README.md
│   ├── data_preprocessing.py
│   ├── data_loading.py
│   ├── main.py
│   ├── model.py
│   └── training.py
└── official_slice_methods/
    └── README.md
```

## Controlled framework

`controlled_framework/` contains the function-level and line-level controlled variants used in RQ2. It uses the same sharded cache format as the main REGCAM artifact. The model and training logic are aligned with `src/regcam/model.py` and `src/regcam/training.py`; the controlled difference is the learning-unit construction in the data-loading layer.

The supported training granularities are:

```text
function
line
```

The region-level REGCAM implementation is located at:

```text
src/regcam/
```

For the line-level variant, `--num_pretrain_units` controls the number of line units sampled per function during pretraining. During classification, validation, and testing, all available units are used and aggregated by learned relevance scores.

## Official slice methods

`official_slice_methods/` lists public repositories for the four slice-level methods considered in RQ2. Their implementations are not included here.

Repository links are provided in:

```text
rq2_variants/official_slice_methods/README.md
```

Quantitative comparisons are reported in the paper.
