import argparse
import os
from dataclasses import dataclass, field
from typing import List

import pytorch_lightning as pl
import torch
import torch.multiprocessing as mp
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.rank_zero import rank_zero_info

from data_loading import GlobalDataModule
from training import ContrastiveLearner, VulDetectionSystem


torch.set_float32_matmul_precision("medium")

try:
    # Helps avoid multiprocessing file-descriptor issues such as
    # "received 0 items of ancdata" when using DataLoader workers.
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


def _resolve_accelerator_devices(gpus, force_cpu=False):
    """Resolve Lightning accelerator/devices from CLI arguments.

    Policy:
      - If CUDA is available and --cpu is not set, use GPU.
      - If --gpus is omitted, default to GPU 0.
      - If --gpus is provided, use exactly those visible CUDA device indices.
      - If CUDA is unavailable, fall back to CPU.
    """
    if force_cpu or not torch.cuda.is_available():
        return "cpu", 1, [], False

    selected_gpus = [0] if not gpus else [int(x) for x in gpus]
    if any(x < 0 for x in selected_gpus):
        raise ValueError(f"GPU indices must be non-negative, got: {selected_gpus}")

    visible_gpu_count = torch.cuda.device_count()
    invalid = [x for x in selected_gpus if x >= visible_gpu_count]
    if invalid:
        raise ValueError(
            f"Requested GPU indices {invalid}, but only {visible_gpu_count} CUDA device(s) "
            "are visible to this process. Check CUDA_VISIBLE_DEVICES or --gpus."
        )

    return "gpu", selected_gpus, selected_gpus, len(selected_gpus) > 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        default=None,
        help="GPU indices to use. If omitted and CUDA is available, REGCAM uses GPU 0.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution even when CUDA is available.",
    )
    parser.add_argument("--data_path", type=str, default="data/processed/FFmpeg+Qemu")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split, sampling, and model initialization.")
    parser.add_argument("--run_dir", type=str, default=None, help="Directory for logs and checkpoints. Default: results/runs/seed_<seed>.")
    parser.add_argument("--no_progress_bar", action="store_true", help="Disable Lightning progress bars for batch/script runs.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--contrast_val_batch_size",
        type=int,
        default=None,
        help="Batch size for contrastive validation. If not set, use --batch_size.",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Batch size for classification validation/test. If not set, use --batch_size.",
    )

    parser.add_argument("--max_epochs", type=int, default=50)

    parser.add_argument(
        "--clip_model_path",
        type=str,
        default=None,
        help="Path to a finished contrastive checkpoint. If set, skip contrastive pretraining.",
    )
    parser.add_argument(
        "--pre_clip_model_path",
        type=str,
        default=None,
        help="Warm-start contrastive pretraining from this .ckpt path. This loads weights only, not Trainer state.",
    )
    parser.add_argument(
        "--resume_contrast_ckpt",
        type=str,
        default=None,
        help="Strictly resume contrastive pretraining from this checkpoint, including optimizer, epoch, scheduler, and Trainer state.",
    )
    parser.add_argument(
        "--cls_model_path",
        type=str,
        default=None,
        help="Optional pretrained classification checkpoint for direct testing.",
    )
    parser.add_argument(
        "--resume_cls_ckpt",
        type=str,
        default=None,
        help="Strictly resume classification training from this checkpoint, including optimizer, epoch, scheduler, and Trainer state.",
    )

    parser.add_argument("--cwe_mode", action="store_true", help="Deprecated compatibility flag; sharded caches are the supported data format.")
    parser.add_argument(
        "--official_split",
        action="store_true",
        help="Treat data_path as a directory containing official train/valid/test sharded-cache directories.",
    )

    parser.add_argument(
        "--num_pretrain_regions",
        type=int,
        default=5,
        help="Number of candidate regions selected per function during regional evidence pretraining.",
    )
    parser.add_argument(
        "--topk_pretrain",
        type=int,
        dest="num_pretrain_regions",
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--pretrain_region_selection",
        type=str,
        default="score_topk",
        choices=[
            "score_topk",
            "sequential",
            "uniform_random",
            "uniform_deterministic",
            "stratified_random",
            "stratified_deterministic",
            "stratified_even",
        ],
        help="Region selection used for contrastive pretraining. Default keeps highest-score regions.",
    )
    parser.add_argument("--max_pairs_per_type", type=int, default=64)
    parser.add_argument(
        "--keep_zero_zero_pos",
        action="store_true",
        help="Include zero-score positive pairs during pretraining.",
    )
    parser.add_argument("--pos_graphs_per_batch", type=int, default=2)

    parser.add_argument("--contrast_epochs", type=int, default=None)
    parser.add_argument("--cls_epochs", type=int, default=None)
    parser.add_argument(
        "--pretrain_only",
        action="store_true",
        help="Only run contrastive pretraining and skip classification training/testing.",
    )
    parser.add_argument("--contrast_limit_val_batches", type=float, default=1.0)
    parser.add_argument("--contrast_check_val_every_n_epoch", type=int, default=1)

    parser.add_argument(
        "--cls_limit_val_batches",
        type=float,
        default=1.0,
        help="Fraction or number of validation batches for classification validation.",
    )
    parser.add_argument(
        "--cls_check_val_every_n_epoch",
        type=int,
        default=1,
        help="Run classification validation every N epochs.",
    )

    parser.add_argument(
        "--debug_log_every_n_steps",
        type=int,
        default=100,
        help="Print pair counts and resource usage every N steps. <=0 disables debug prints.",
    )
    parser.add_argument("--disable_resource_monitor", action="store_true")

    # DataLoader controls.
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch_factor", type=int, default=1)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--persistent_workers", action="store_true")

    args = parser.parse_args()

    # Avoid ambiguous checkpoint semantics.
    if args.resume_contrast_ckpt and args.pre_clip_model_path:
        raise ValueError(
            "Do not use --resume_contrast_ckpt and --pre_clip_model_path together. "
            "--resume_contrast_ckpt is strict Trainer resume; --pre_clip_model_path is weight warm-start only."
        )
    if args.resume_contrast_ckpt and args.clip_model_path:
        raise ValueError(
            "Do not use --resume_contrast_ckpt and --clip_model_path together. "
            "--clip_model_path skips contrastive pretraining."
        )
    if args.resume_cls_ckpt and args.cls_model_path:
        raise ValueError(
            "Do not use --resume_cls_ckpt and --cls_model_path together. "
            "--resume_cls_ckpt resumes classification training; --cls_model_path is for direct testing."
        )

    if args.run_dir is None:
        args.run_dir = os.path.join("results", "runs", f"seed_{args.seed}")
    os.makedirs(args.run_dir, exist_ok=True)

    pl.seed_everything(args.seed, workers=True)
    rank_zero_info(vars(args))

    data_module = GlobalDataModule(
        data_path=args.data_path,
        batch_size=args.batch_size,
        contrast_val_batch_size=args.contrast_val_batch_size,
        eval_batch_size=args.eval_batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        emb_dim=128,
        seed=args.seed,
        cwe_mode=args.cwe_mode,
        official_split=args.official_split,
        num_pretrain_regions=args.num_pretrain_regions,
        pretrain_region_selection=args.pretrain_region_selection,
        max_pairs_per_type=args.max_pairs_per_type,
        drop_zero_zero_pos=not args.keep_zero_zero_pos,
        pos_graphs_per_batch=args.pos_graphs_per_batch,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
    )
    data_module.prepare_data()
    data_module.setup(stage="fit")

    accelerator, devices, selected_gpus, multi_gpu = _resolve_accelerator_devices(
        args.gpus,
        force_cpu=args.cpu,
    )
    rank_zero_info(
        f"Resolved compute backend: accelerator={accelerator}, "
        f"devices={devices}, selected_gpus={selected_gpus}"
    )

    model_args = ModelArgs(
        hidden_dim=128,
        max_epochs=args.max_epochs,
        gpus=selected_gpus,
        debug_log_every_n_steps=args.debug_log_every_n_steps,
        enable_resource_monitor=not args.disable_resource_monitor,
    )
    rank_zero_info(f"Model helper device: {model_args.device}")
    lr = 1e-4

    contrast_epochs = args.contrast_epochs if args.contrast_epochs is not None else args.max_epochs
    cls_epochs = args.cls_epochs if args.cls_epochs is not None else args.max_epochs

    contrast_ckpt_dir = os.path.join(args.run_dir, "checkpoints", "contrast")
    cls_ckpt_dir = os.path.join(args.run_dir, "checkpoints", "classification")
    os.makedirs(contrast_ckpt_dir, exist_ok=True)
    os.makedirs(cls_ckpt_dir, exist_ok=True)

    # =========================
    # 1. Contrastive pretraining
    # =========================
    if not args.clip_model_path:
        if args.resume_contrast_ckpt:
            rank_zero_info(f"\nStrictly resuming contrastive pretraining from: {args.resume_contrast_ckpt}")
            # For strict resume, instantiate normally and let Trainer.fit(..., ckpt_path=...)
            # restore model weights, optimizer, scheduler, epoch, and callbacks.
            contrast_model = ContrastiveLearner(model_args, lr)
            contrast_fit_ckpt_path = args.resume_contrast_ckpt
        elif args.pre_clip_model_path:
            rank_zero_info(f"\nWarm-starting contrastive pretraining from weights: {args.pre_clip_model_path}")
            contrast_model = ContrastiveLearner.load_from_checkpoint(
                args.pre_clip_model_path,
                model_args=model_args,
                lr=lr,
            )
            contrast_fit_ckpt_path = None
        else:
            contrast_model = ContrastiveLearner(model_args, lr)
            contrast_fit_ckpt_path = None

        contrast_best_checkpoint = ModelCheckpoint(
            dirpath=contrast_ckpt_dir,
            filename="best-contrast-{epoch:02d}-{val_loss:.2f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        )
        contrast_all_checkpoint = ModelCheckpoint(
            dirpath=contrast_ckpt_dir,
            filename="{epoch:03d}",
            every_n_epochs=1,
            save_top_k=-1,
            save_last=True,
        )

        contrast_trainer = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            strategy="ddp_find_unused_parameters_true" if multi_gpu else "auto",
            max_epochs=contrast_epochs,
            callbacks=[contrast_best_checkpoint, contrast_all_checkpoint],
            log_every_n_steps=10,
            deterministic=True,
            logger=pl.loggers.CSVLogger(save_dir=args.run_dir, name="contrast_logs"),
            default_root_dir=args.run_dir,
            enable_progress_bar=not args.no_progress_bar,
            limit_val_batches=args.contrast_limit_val_batches,
            check_val_every_n_epoch=args.contrast_check_val_every_n_epoch,
            num_sanity_val_steps=0,
        )

        contrast_trainer.fit(
            contrast_model,
            train_dataloaders=data_module.contrast_train_dataloader(),
            val_dataloaders=data_module.contrast_val_dataloader(),
            ckpt_path=contrast_fit_ckpt_path,
        )

        last_contrast_path = (
            contrast_best_checkpoint.best_model_path
            or contrast_all_checkpoint.last_model_path
            or args.resume_contrast_ckpt
            or args.pre_clip_model_path
        )
        rank_zero_info(f"\nSelected contrastive checkpoint for downstream classification: {last_contrast_path}")
    else:
        last_contrast_path = args.clip_model_path
        rank_zero_info(f"\nUsing provided contrastive checkpoint and skipping pretraining: {last_contrast_path}")

    if args.pretrain_only:
        rank_zero_info("\npretrain_only is set. Skip classification training and testing.")
        return

    if not last_contrast_path:
        raise RuntimeError(
            "No contrastive checkpoint is available for classification. "
            "Check contrastive training logs and checkpoint paths."
        )

    # =========================
    # 2. Direct classification test
    # =========================
    if args.cls_model_path:
        cls_model = VulDetectionSystem(last_contrast_path, model_args, lr)
        rank_zero_info(f"\ncls_model_path provided. Testing checkpoint: {args.cls_model_path}")
        tester = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            strategy="ddp_find_unused_parameters_true" if multi_gpu else "auto",
            logger=pl.loggers.CSVLogger(save_dir=args.run_dir, name="direct_test_logs"),
            default_root_dir=args.run_dir,
            enable_progress_bar=not args.no_progress_bar,
        )
        tester.test(cls_model, dataloaders=data_module.test_dataloader(), ckpt_path=args.cls_model_path)
        return

    # =========================
    # 3. Classification training
    # =========================
    rank_zero_info(f"\nLoading contrast model from: {last_contrast_path}")
    cls_model = VulDetectionSystem(last_contrast_path, model_args, lr)

    f1_checkpoint = ModelCheckpoint(
        dirpath=cls_ckpt_dir,
        monitor="val_f1",
        filename="best-cls-{epoch}-{val_f1:.2f}",
        mode="max",
        save_top_k=1,
        save_last=True,
    )

    cls_trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy="ddp_find_unused_parameters_true" if multi_gpu else "auto",
        max_epochs=cls_epochs,
        callbacks=[f1_checkpoint],
        logger=pl.loggers.CSVLogger(save_dir=args.run_dir, name="classification_logs"),
        default_root_dir=args.run_dir,
        enable_progress_bar=not args.no_progress_bar,
        limit_val_batches=args.cls_limit_val_batches,
        check_val_every_n_epoch=args.cls_check_val_every_n_epoch,
        num_sanity_val_steps=0,
    )

    if args.resume_cls_ckpt:
        rank_zero_info(f"\nStrictly resuming classification training from: {args.resume_cls_ckpt}")

    cls_trainer.fit(
        cls_model,
        train_dataloaders=data_module.train_dataloader(),
        val_dataloaders=data_module.val_dataloader(),
        ckpt_path=args.resume_cls_ckpt,
    )

    best_path = f1_checkpoint.best_model_path
    if not best_path:
        raise RuntimeError("No validation-F1 checkpoint was saved")
    rank_zero_info(f"Testing validation-best F1 checkpoint: {best_path}")
    test_metrics = cls_trainer.test(
        dataloaders=data_module.test_dataloader(), ckpt_path=best_path
    )
    rank_zero_info(f"TEST_RESULT Best F1: {test_metrics}")


@dataclass
class ModelArgs:
    input_dim: int = 128
    hidden_dim: int = 128
    contrast_dim: int = 64
    cls_hidden: int = 64
    num_layers: int = 10
    max_epochs: int = 50
    gpus: List[int] = field(default_factory=lambda: [0])
    debug_log_every_n_steps: int = 100
    enable_resource_monitor: bool = True
    device: torch.device = field(init=False)

    def __post_init__(self):
        if self.gpus and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.gpus[0]}")
        else:
            self.device = torch.device("cpu")


if __name__ == "__main__":
    main()
