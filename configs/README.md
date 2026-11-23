# Training settings

The main command accepts explicit settings for epochs, batch sizes, seed, region sampling and device selection. The default settings use 128-dimensional embeddings, an AdamW learning rate of 1e-4, and a validation-F1 checkpoint for classification.

Example:

```bash
python src/regcam/main.py --data_path data/processed/example --batch_size 16 \
  --contrast_epochs 50 --cls_epochs 50 --seed 42 --gpus 0
```
