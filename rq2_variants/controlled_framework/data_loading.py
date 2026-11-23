import os
import math
import random
import hashlib
import bisect
from collections import defaultdict, OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler, Sampler, Dataset, Subset
from torch_geometric.data import Batch
from pytorch_lightning.utilities.rank_zero import rank_zero_info


def _torch_load_cpu(path):
    """Load torch objects across PyTorch versions, including custom PyG Data."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _is_sharded_cache_dir(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "meta.pt"))


class ShardedGraphDataset(Dataset):
    """Lazy dataset for shard_XXXXX.pt files produced by build_sharded_cache.py.

    Each shard contains a list of torch_geometric.data.Data objects. meta.pt keeps
    labels and region-supervision flags so samplers do not have to load every
    graph during initialization.
    """

    def __init__(self, cache_dir, max_cached_shards=2):
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "meta.pt"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing sharded-cache metadata: {meta_path}")

        self.meta = _torch_load_cpu(meta_path)
        self.shard_files = [str(x) for x in self.meta["shard_files"]]
        self.shard_sizes = [int(x) for x in self.meta["shard_sizes"]]
        self.cum_sizes = []
        total = 0
        for n in self.shard_sizes:
            total += n
            self.cum_sizes.append(total)
        self.total = int(self.meta.get("num_samples", total))

        self.labels = [int(x) for x in self.meta.get("labels", [])]
        self.has_pos_region = [bool(x) for x in self.meta.get("has_pos_region", [])]
        self.file_names = [str(x) for x in self.meta.get("file_names", [])]

        if len(self.labels) not in (0, self.total):
            raise ValueError(f"labels length {len(self.labels)} does not match dataset length {self.total}")
        if len(self.has_pos_region) not in (0, self.total):
            raise ValueError(f"has_pos_region length {len(self.has_pos_region)} does not match dataset length {self.total}")

        self.max_cached_shards = max(1, int(max_cached_shards))
        self._cache = OrderedDict()

    def __len__(self):
        return self.total

    def _locate(self, idx):
        if idx < 0:
            idx += self.total
        if idx < 0 or idx >= self.total:
            raise IndexError(idx)
        shard_id = bisect.bisect_right(self.cum_sizes, idx)
        prev = 0 if shard_id == 0 else self.cum_sizes[shard_id - 1]
        return shard_id, idx - prev

    def _load_shard(self, shard_id):
        if shard_id in self._cache:
            self._cache.move_to_end(shard_id)
            return self._cache[shard_id]

        path = self.cache_dir / self.shard_files[shard_id]
        shard = _torch_load_cpu(path)
        self._cache[shard_id] = shard
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return shard

    def __getitem__(self, idx):
        shard_id, offset = self._locate(int(idx))
        return self._load_shard(shard_id)[offset]

    def __getitems__(self, indices):
        return [self[int(i)] for i in indices]

    def get_label(self, idx):
        if self.labels:
            return self.labels[int(idx)]
        sample = self[int(idx)]
        return int(sample.y.view(-1)[0].item())

    def get_has_pos_region(self, idx):
        if self.has_pos_region:
            return self.has_pos_region[int(idx)]
        sample = self[int(idx)]
        return bool((sample.region_score > 0).any().item())

    def get_file_name(self, idx):
        if self.file_names:
            return self.file_names[int(idx)]
        return str(getattr(self[int(idx)], "file_name", ""))


def _dataset_label_at(dataset, idx):
    if hasattr(dataset, "get_label"):
        return int(dataset.get_label(int(idx)))
    if isinstance(dataset, Subset):
        return _dataset_label_at(dataset.dataset, int(dataset.indices[int(idx)]))
    sample = dataset[int(idx)]
    return int(sample.y.view(-1)[0].item())


def _dataset_has_pos_region_at(dataset, idx):
    if hasattr(dataset, "get_has_pos_region"):
        return bool(dataset.get_has_pos_region(int(idx)))
    if isinstance(dataset, Subset):
        return _dataset_has_pos_region_at(dataset.dataset, int(dataset.indices[int(idx)]))
    sample = dataset[int(idx)]
    return (
        hasattr(sample, "region_score")
        and torch.is_tensor(sample.region_score)
        and bool((sample.region_score > 0).any().item())
    )


def _dataset_has_supervised_unit_at(dataset, idx):
    y = _dataset_label_at(dataset, idx)
    return bool(y == 1 or _dataset_has_pos_region_at(dataset, idx))


def _unwrap_to_base_dataset_and_index(dataset, idx):
    """Resolve nested torch.utils.data.Subset indices back to the base dataset."""
    cur = dataset
    real_idx = int(idx)
    while isinstance(cur, Subset):
        real_idx = int(cur.indices[real_idx])
        cur = cur.dataset
    return cur, real_idx


def _dataset_shard_id_at(dataset, idx):
    """Return shard id for a possibly nested Subset[Subset[ShardedGraphDataset]]."""
    base, real_idx = _unwrap_to_base_dataset_and_index(dataset, idx)
    if isinstance(base, ShardedGraphDataset):
        shard_id, _ = base._locate(real_idx)
        return shard_id
    return None


def _dataset_is_sharded_subset(dataset):
    if len(dataset) == 0:
        return False
    try:
        return _dataset_shard_id_at(dataset, 0) is not None
    except Exception:
        return False


class ShardAwareSupervisedUnitBatchSampler(Sampler):
    """Shard-local contrastive sampler for sharded caches.

    It avoids making each batch randomly touch many different shard files, while
    still trying to include samples with usable unit supervision.
    """

    def __init__(self, dataset, batch_size: int, pos_graphs_per_batch: int = 2, seed: int = 42, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.pos_graphs_per_batch = min(int(pos_graphs_per_batch), self.batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.groups = defaultdict(lambda: {"pos": [], "other": [], "all": []})

        for local_idx in range(len(dataset)):
            shard_id = _dataset_shard_id_at(dataset, local_idx)
            if shard_id is None:
                raise ValueError(
                    "ShardAwareSupervisedUnitBatchSampler requires a ShardedGraphDataset "
                    "or nested Subset over ShardedGraphDataset."
                )
            self.groups[shard_id]["all"].append(local_idx)
            if _dataset_has_supervised_unit_at(dataset, local_idx):
                self.groups[shard_id]["pos"].append(local_idx)
            else:
                self.groups[shard_id]["other"].append(local_idx)

        self.shard_ids = sorted(self.groups.keys())
        total_pos = sum(len(g["pos"]) for g in self.groups.values())
        if total_pos == 0:
            rank_zero_info("[Warning] No positive/supervised samples found. Contrastive batches may be skipped.")
        rank_zero_info(
            f"[ShardAwareSampler] shards={len(self.shard_ids)}, samples={len(dataset)}, "
            f"positives={total_pos}, batch_size={self.batch_size}"
        )

    def __iter__(self):
        rng = random.Random(self.seed)
        shard_ids = self.shard_ids.copy()
        rng.shuffle(shard_ids)

        def draw(pool, ptr, k, fallback_pool):
            selected = []
            for _ in range(k):
                if len(fallback_pool) == 0:
                    break
                if len(pool) == 0:
                    selected.append(rng.choice(fallback_pool))
                    continue
                if ptr >= len(pool):
                    rng.shuffle(pool)
                    ptr = 0
                selected.append(pool[ptr])
                ptr += 1
            return selected, ptr

        for shard_id in shard_ids:
            group = self.groups[shard_id]
            shard_all = group["all"].copy()
            pos_pool = group["pos"].copy()
            other_pool = group["other"].copy()
            rng.shuffle(shard_all)
            rng.shuffle(pos_pool)
            rng.shuffle(other_pool)
            pos_ptr = 0
            other_ptr = 0
            num_batches = len(shard_all) // self.batch_size if self.drop_last else math.ceil(len(shard_all) / self.batch_size)
            for _ in range(num_batches):
                batch = []
                pos_samples, pos_ptr = draw(pos_pool, pos_ptr, self.pos_graphs_per_batch, shard_all)
                batch.extend(pos_samples)
                rest_k = self.batch_size - len(batch)
                other_samples, other_ptr = draw(other_pool, other_ptr, rest_k, shard_all)
                batch.extend(other_samples)

                deduped = []
                seen = set()
                for x in batch:
                    if x not in seen:
                        seen.add(x)
                        deduped.append(x)
                batch = deduped

                while len(batch) < self.batch_size and len(shard_all) > 0:
                    x = rng.choice(shard_all)
                    if x not in seen:
                        seen.add(x)
                        batch.append(x)
                    elif len(seen) >= len(shard_all):
                        break

                if self.drop_last and len(batch) < self.batch_size:
                    continue
                rng.shuffle(batch)
                yield batch

    def __len__(self):
        total = 0
        for group in self.groups.values():
            n = len(group["all"])
            total += n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)
        return total


class ShardAwareWeightedBatchSampler(Sampler):
    """Shard-local weighted-ish batch sampler for classification.

    It avoids WeightedRandomSampler randomly touching many shard files. When both
    classes exist in a shard, it roughly balances labels inside each batch.
    """

    def __init__(self, dataset, batch_size: int, seed: int = 42, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.groups = defaultdict(lambda: {0: [], 1: [], "all": []})

        for local_idx in range(len(dataset)):
            shard_id = _dataset_shard_id_at(dataset, local_idx)
            if shard_id is None:
                raise ValueError(
                    "ShardAwareWeightedBatchSampler requires a ShardedGraphDataset "
                    "or nested Subset over ShardedGraphDataset."
                )
            y = int(_dataset_label_at(dataset, local_idx))
            if y not in (0, 1):
                y = 1 if y > 0 else 0
            self.groups[shard_id][y].append(local_idx)
            self.groups[shard_id]["all"].append(local_idx)

        self.shard_ids = sorted(self.groups.keys())
        n0 = sum(len(g[0]) for g in self.groups.values())
        n1 = sum(len(g[1]) for g in self.groups.values())
        rank_zero_info(
            f"[ShardAwareWeightedBatchSampler] shards={len(self.shard_ids)}, samples={len(dataset)}, "
            f"class0={n0}, class1={n1}, batch_size={self.batch_size}"
        )

    def __iter__(self):
        rng = random.Random(self.seed)
        shard_ids = self.shard_ids.copy()
        rng.shuffle(shard_ids)

        for shard_id in shard_ids:
            group = self.groups[shard_id]
            all_pool = group["all"].copy()
            neg_pool = group[0].copy()
            pos_pool = group[1].copy()
            rng.shuffle(all_pool)
            rng.shuffle(neg_pool)
            rng.shuffle(pos_pool)
            if len(all_pool) == 0:
                continue

            num_batches = len(all_pool) // self.batch_size if self.drop_last else math.ceil(len(all_pool) / self.batch_size)
            neg_ptr = 0
            pos_ptr = 0
            all_ptr = 0

            def draw_from(pool, ptr, k):
                out = []
                if len(pool) == 0:
                    return out, ptr
                for _ in range(k):
                    if ptr >= len(pool):
                        rng.shuffle(pool)
                        ptr = 0
                    out.append(pool[ptr])
                    ptr += 1
                return out, ptr

            for _ in range(num_batches):
                batch = []
                if len(pos_pool) > 0 and len(neg_pool) > 0:
                    pos_k = max(1, self.batch_size // 2)
                    neg_k = self.batch_size - pos_k
                    pos_items, pos_ptr = draw_from(pos_pool, pos_ptr, pos_k)
                    neg_items, neg_ptr = draw_from(neg_pool, neg_ptr, neg_k)
                    batch.extend(pos_items)
                    batch.extend(neg_items)
                else:
                    items, all_ptr = draw_from(all_pool, all_ptr, self.batch_size)
                    batch.extend(items)

                deduped = []
                seen = set()
                for x in batch:
                    if x not in seen:
                        seen.add(x)
                        deduped.append(x)
                batch = deduped

                while len(batch) < self.batch_size and len(all_pool) > 0:
                    if all_ptr >= len(all_pool):
                        rng.shuffle(all_pool)
                        all_ptr = 0
                    x = all_pool[all_ptr]
                    all_ptr += 1
                    if x not in seen:
                        seen.add(x)
                        batch.append(x)
                    elif len(seen) >= len(all_pool):
                        break

                if self.drop_last and len(batch) < self.batch_size:
                    continue
                rng.shuffle(batch)
                yield batch

    def __len__(self):
        total = 0
        for group in self.groups.values():
            n = len(group["all"])
            total += n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)
        return total

class ShardAwareSequentialBatchSampler(Sampler):
    """
    Shard-local sequential batch sampler for validation/test.

    It preserves the evaluation set exactly, but changes iteration order so that
    samples from the same shard are visited together. This avoids repeatedly
    loading and evicting shard_XXXXX.pt files during validation/test.

    Unlike ShardAwareWeightedBatchSampler, this sampler does NOT balance labels
    and does NOT oversample. It is suitable for val/test.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        drop_last: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

        self.groups = defaultdict(list)

        for local_idx in range(len(dataset)):
            shard_id = _dataset_shard_id_at(dataset, local_idx)
            if shard_id is None:
                raise ValueError(
                    "ShardAwareSequentialBatchSampler requires a ShardedGraphDataset "
                    "or nested Subset over ShardedGraphDataset."
                )
            self.groups[shard_id].append(local_idx)

        self.shard_ids = sorted(self.groups.keys())

        rank_zero_info(
            f"[ShardAwareSequentialBatchSampler] shards={len(self.shard_ids)}, "
            f"samples={len(dataset)}, batch_size={self.batch_size}"
        )

    def __iter__(self):
        for shard_id in self.shard_ids:
            group = self.groups[shard_id]
            for start in range(0, len(group), self.batch_size):
                batch = group[start:start + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                yield batch

    def __len__(self):
        total = 0
        for group in self.groups.values():
            n = len(group)
            total += n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)
        return total

class SupervisedUnitBatchSampler(Sampler):
    """
    Batch sampler for contrastive pretraining.

    For line granularity it tries to put a few samples with positive unit
    supervision in every batch. For function granularity, vulnerable functions are
    treated as positive supervised units.
    """

    def __init__(self, dataset, batch_size: int, pos_graphs_per_batch: int = 2, seed: int = 42, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.pos_graphs_per_batch = min(int(pos_graphs_per_batch), self.batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)

        self.pos_indices = []
        self.other_indices = []

        for idx in range(len(dataset)):
            if _dataset_has_supervised_unit_at(dataset, idx):
                self.pos_indices.append(idx)
            else:
                self.other_indices.append(idx)

        self.all_indices = list(range(len(dataset)))
        if len(self.pos_indices) == 0:
            rank_zero_info("[Warning] No positive/supervised samples found. Contrastive batches may be skipped.")

    def __iter__(self):
        rng = random.Random(self.seed)
        num_samples = len(self.dataset)
        num_batches = num_samples // self.batch_size if self.drop_last else math.ceil(num_samples / self.batch_size)

        pos_pool = self.pos_indices.copy()
        other_pool = self.other_indices.copy()
        rng.shuffle(pos_pool)
        rng.shuffle(other_pool)
        pos_ptr = 0
        other_ptr = 0

        def draw(pool, ptr, k, fallback):
            selected = []
            for _ in range(k):
                if len(pool) == 0:
                    selected.append(rng.choice(fallback))
                    continue
                if ptr >= len(pool):
                    rng.shuffle(pool)
                    ptr = 0
                selected.append(pool[ptr])
                ptr += 1
            return selected, ptr

        for _ in range(num_batches):
            batch = []
            pos_samples, pos_ptr = draw(pos_pool, pos_ptr, self.pos_graphs_per_batch, self.all_indices)
            batch.extend(pos_samples)
            rest_k = self.batch_size - len(batch)
            other_samples, other_ptr = draw(other_pool, other_ptr, rest_k, self.all_indices)
            batch.extend(other_samples)
            rng.shuffle(batch)
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch

    def __len__(self):
        return len(self.dataset) // self.batch_size if self.drop_last else math.ceil(len(self.dataset) / self.batch_size)


class GlobalDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_path: str,
        batch_size: int = 32,
        contrast_val_batch_size: int = None,
        eval_batch_size: int = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        emb_dim: int = 128,
        seed: int = 42,
        official_split: bool = False,
        granularity: str = "function",
        num_pretrain_units: int = 5,
        pretrain_unit_selection: str = "score_topk",
        max_pairs_per_type: int = 64,
        drop_zero_zero_pos: bool = True,
        pos_graphs_per_batch: int = 2,
        num_workers: int = 0,
        prefetch_factor: int = 1,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ):
        super().__init__()
        if granularity not in {"function", "line"}:
            raise ValueError(
                f"Unsupported controlled granularity: {granularity}. "
                "Use src/regcam for the region-level REGCAM experiment."
            )

        self.data_path = data_path
        self.batch_size = int(batch_size)
        self.contrast_val_batch_size = int(contrast_val_batch_size) if contrast_val_batch_size is not None else int(batch_size)
        self.eval_batch_size = int(eval_batch_size) if eval_batch_size is not None else int(batch_size)
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.emb_dim = int(emb_dim)
        self.seed = int(seed)
        self.granularity = granularity
        self.num_pretrain_units = int(num_pretrain_units)
        if self.num_pretrain_units <= 0:
            raise ValueError("num_pretrain_units must be positive")
        self.pretrain_unit_selection = pretrain_unit_selection
        self.official_split = bool(official_split)

        self.max_pairs_per_type = int(max_pairs_per_type)
        self.drop_zero_zero_pos = bool(drop_zero_zero_pos)
        self.pos_graphs_per_batch = int(pos_graphs_per_batch)

        self.num_workers = int(num_workers)
        self.prefetch_factor = int(prefetch_factor)
        self.pin_memory = bool(pin_memory)
        self.persistent_workers = bool(persistent_workers)

        self.global_train = None
        self.global_val = None
        self.global_test = None
        self.contrast_train = None
        self.contrast_val = None

    def prepare_data(self):
        if self.official_split:
            if not os.path.isdir(self.data_path):
                raise FileNotFoundError(
                    f"In official_split mode, data_path must be a directory containing train/valid/test sharded-cache directories: {self.data_path}"
                )
            if not self._has_official_split_shards():
                raise FileNotFoundError(
                    f"Expected train/valid/test sharded-cache directories under {self.data_path}. "
                    "Each split directory must contain a meta.pt file."
                )
            return

        if not _is_sharded_cache_dir(self.data_path):
            raise FileNotFoundError(
                f"Data path must be a REGCAM RQ2 sharded-cache directory containing meta.pt: {self.data_path}"
            )

    def _find_split_cache(self, split_name: str) -> str:
        aliases = {"valid": ("valid", "val"), "train": ("train",), "test": ("test",)}[split_name]
        candidates = []
        for name in sorted(os.listdir(self.data_path)):
            full = os.path.join(self.data_path, name)
            if not _is_sharded_cache_dir(full):
                continue
            lower = name.lower()
            tokens = lower.replace("-", "_").split("_")
            if any(alias in tokens or lower.endswith(alias) for alias in aliases):
                candidates.append(full)
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected exactly one {split_name} sharded-cache directory in {self.data_path}, "
                f"found {len(candidates)}: {candidates}"
            )
        return candidates[0]

    def _has_official_split_shards(self) -> bool:
        if not os.path.isdir(self.data_path):
            return False
        try:
            self._find_split_cache("train")
            self._find_split_cache("valid")
            self._find_split_cache("test")
            return True
        except FileNotFoundError:
            return False

    def setup(self, stage: str = None):
        if self.official_split:
            train_path = self._find_split_cache("train")
            val_path = self._find_split_cache("valid")
            test_path = self._find_split_cache("test")
            rank_zero_info(f"Loading official train sharded cache: {train_path}")
            rank_zero_info(f"Loading official valid sharded cache: {val_path}")
            rank_zero_info(f"Loading official test sharded cache: {test_path}")
            self.global_train = ShardedGraphDataset(train_path)
            self.global_val = ShardedGraphDataset(val_path)
            self.global_test = ShardedGraphDataset(test_path)
        else:
            rank_zero_info(f"Loading sharded cache: {self.data_path}")
            full_dataset = ShardedGraphDataset(self.data_path)
            self._safe_data_split(full_dataset)

        n_ct = int(0.8 * len(self.global_train))
        n_cv = len(self.global_train) - n_ct
        g = torch.Generator().manual_seed(self.seed)
        self.contrast_train, self.contrast_val = random_split(self.global_train, [n_ct, n_cv], generator=g)

        if not self.official_split:
            self._verify_data_isolation()

    def _safe_data_split(self, full_dataset):
        total = len(full_dataset)
        train_size = int(self.train_ratio * total)
        val_size = int(self.val_ratio * total)
        test_size = total - train_size - val_size
        generator = torch.Generator().manual_seed(self.seed)
        self.global_train, self.global_val, self.global_test = random_split(
            full_dataset, [train_size, val_size, test_size], generator=generator
        )
        contrast_train_size = int(0.8 * len(self.global_train))
        contrast_val_size = len(self.global_train) - contrast_train_size
        self.contrast_train, self.contrast_val = random_split(
            self.global_train, [contrast_train_size, contrast_val_size], generator=generator
        )

    def _verify_data_isolation(self):
        train_indices = set(self.global_train.indices)
        val_indices = set(self.global_val.indices)
        test_indices = set(self.global_test.indices)
        assert train_indices.isdisjoint(val_indices), "There is overlap between train and val"
        assert train_indices.isdisjoint(test_indices), "There is overlap between train and test"
        assert val_indices.isdisjoint(test_indices), "There is overlap between val and test"

        contrast_train_real_indices = {self.global_train.indices[i] for i in self.contrast_train.indices}
        contrast_val_real_indices = {self.global_train.indices[i] for i in self.contrast_val.indices}
        assert contrast_train_real_indices.issubset(train_indices), "Contrastive training set data leakage"
        assert contrast_val_real_indices.issubset(train_indices), "Contrastive validation set data leakage"

    def _create_weighted_sampler(self, subset):
        labels = [_dataset_label_at(subset, i) for i in range(len(subset))]
        label_tensor = torch.tensor(labels, dtype=torch.long)
        class_counts = torch.bincount(label_tensor, minlength=2).float().clamp(min=1.0)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[label_tensor]
        return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    def _loader_kwargs(self):
        kwargs = {"num_workers": self.num_workers, "pin_memory": self.pin_memory}
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = self.persistent_workers
        return kwargs

    def contrast_train_dataloader(self):
        sampler_cls = (
            ShardAwareSupervisedUnitBatchSampler
            if _dataset_is_sharded_subset(self.contrast_train)
            else SupervisedUnitBatchSampler
        )
        if sampler_cls is ShardAwareSupervisedUnitBatchSampler:
            rank_zero_info("[DataLoader] Using shard-aware contrast train sampler")
        return DataLoader(
            self.contrast_train,
            batch_sampler=sampler_cls(
                self.contrast_train,
                batch_size=self.batch_size,
                pos_graphs_per_batch=self.pos_graphs_per_batch,
                seed=self.seed,
            ),
            collate_fn=self._contrastive_collate,
            **self._loader_kwargs(),
        )

    def contrast_val_dataloader(self):
        sampler_cls = (
            ShardAwareSupervisedUnitBatchSampler
            if _dataset_is_sharded_subset(self.contrast_val)
            else SupervisedUnitBatchSampler
        )
        if sampler_cls is ShardAwareSupervisedUnitBatchSampler:
            rank_zero_info("[DataLoader] Using shard-aware contrast val sampler")
        return DataLoader(
            self.contrast_val,
            batch_sampler=sampler_cls(
                self.contrast_val,
                batch_size=self.contrast_val_batch_size,
                pos_graphs_per_batch=self.pos_graphs_per_batch,
                seed=self.seed + 1,
            ),
            collate_fn=self._contrastive_collate,
            **self._loader_kwargs(),
        )

    def train_dataloader(self):
        if _dataset_is_sharded_subset(self.global_train):
            rank_zero_info("[DataLoader] Using shard-aware weighted train sampler")
            return DataLoader(
                self.global_train,
                batch_sampler=ShardAwareWeightedBatchSampler(
                    self.global_train,
                    batch_size=self.batch_size,
                    seed=self.seed,
                ),
                collate_fn=self._classification_collate,
                **self._loader_kwargs(),
            )
        return DataLoader(
            self.global_train,
            batch_size=self.batch_size,
            sampler=self._create_weighted_sampler(self.global_train),
            shuffle=False,
            collate_fn=self._classification_collate,
            **self._loader_kwargs(),
        )

    def val_dataloader(self):
        if _dataset_is_sharded_subset(self.global_val):
            rank_zero_info("[DataLoader] Using shard-aware sequential val sampler")
            return DataLoader(
                self.global_val,
                batch_sampler=ShardAwareSequentialBatchSampler(
                    self.global_val,
                    batch_size=self.eval_batch_size,
                    drop_last=False,
                ),
                collate_fn=self._classification_collate,
                **self._loader_kwargs(),
            )

        return DataLoader(
            self.global_val,
            batch_size=self.eval_batch_size,
            collate_fn=self._classification_collate,
            **self._loader_kwargs(),
        )

    def test_dataloader(self):
        if _dataset_is_sharded_subset(self.global_test):
            rank_zero_info("[DataLoader] Using shard-aware sequential test sampler")
            return DataLoader(
                self.global_test,
                batch_sampler=ShardAwareSequentialBatchSampler(
                    self.global_test,
                    batch_size=self.eval_batch_size,
                    drop_last=False,
                ),
                collate_fn=self._classification_collate,
                **self._loader_kwargs(),
            )

        return DataLoader(
            self.global_test,
            batch_size=self.eval_batch_size,
            collate_fn=self._classification_collate,
            **self._loader_kwargs(),
        )

    def _classification_collate(self, batch):
        """Build classification/evaluation batches with all available units.

        Function granularity has one unit; line granularity uses all
        generated units for each function and pad to the batch maximum.
        """
        try:
            return self._build_unit_batch(
                batch,
                target_units=None,
                selection_mode="all",
                include_supervision=False,
            )
        except Exception as e:
            print(f"Collate error: {str(e)}")
            torch.save(batch, "error_batch.pt")
            raise

    def _contrastive_collate(self, batch):
        batch_data = self._build_unit_batch(
            batch,
            target_units=self.num_pretrain_units,
            selection_mode=self.pretrain_unit_selection,
        )
        B = batch_data.num_graphs
        valid_unit_mask = batch_data.region_semantic_emb_mask.bool()
        graph_labels = batch_data.y.view(-1).long()

        if self.granularity == "function":
            unit_score_sup_mask = valid_unit_mask
        else:
            graph_has_positive_unit = ((batch_data.region_score > 0) & valid_unit_mask).any(dim=1)
            graph_has_unit_supervision = (
                (graph_labels == 0)
                | ((graph_labels == 1) & graph_has_positive_unit)
            )
            unit_score_sup_mask = valid_unit_mask & graph_has_unit_supervision[:, None]

        batch_data.region_score_sup_mask = unit_score_sup_mask

        region_to_graph = []
        region_pairs = []
        for b in range(B):
            usable_units = torch.where(unit_score_sup_mask[b])[0]
            region_pairs.extend([(b, r) for r in usable_units.tolist()])
            region_to_graph.extend([b] * len(usable_units))

        total_units = len(region_pairs)
        if total_units == 0:
            batch_data.pair_counts = self._empty_pair_counts(B, valid_unit_mask, unit_score_sup_mask, graph_labels)
            return self._empty_contrastive_batch(batch_data)

        region_to_graph = torch.tensor(region_to_graph, dtype=torch.long)
        batch_indices = torch.LongTensor([b for (b, r) in region_pairs])
        region_indices = torch.LongTensor([r for (b, r) in region_pairs])

        same_graph_mask = region_to_graph.unsqueeze(1) == region_to_graph.unsqueeze(0)
        upper_tri_mask = torch.triu(torch.ones((total_units, total_units), dtype=torch.bool), diagonal=1)
        intra_mask = same_graph_mask & upper_tri_mask
        cross_mask = (~same_graph_mask) & upper_tri_mask

        sem_emb = batch_data.region_semantic_emb[batch_indices, region_indices]
        stru_emb = batch_data.region_structural_emb[batch_indices, region_indices]
        combined_emb = torch.cat([sem_emb, stru_emb], dim=-1)
        sim_matrix = F.cosine_similarity(combined_emb.unsqueeze(1), combined_emb.unsqueeze(0), dim=-1)
        sim_strength = (sim_matrix + 1.0) / 2.0

        scores = batch_data.region_score[batch_indices, region_indices].float()
        score_i = scores.unsqueeze(1)
        score_j = scores.unsqueeze(0)
        score_diff = torch.abs(score_i - score_j)
        score_range = scores.max() - scores.min()
        score_diff_norm = score_diff / score_range.clamp(min=1e-8)
        score_closeness = (1.0 - score_diff_norm).clamp(min=0.0, max=1.0)
        score_separation = score_diff_norm.clamp(min=0.0, max=1.0)

        is_positive_unit = scores > 0
        pos_i = is_positive_unit.unsqueeze(1)
        pos_j = is_positive_unit.unsqueeze(0)
        pos_candidate = pos_i & pos_j
        neg_candidate = pos_i ^ pos_j

        intra_pos_candidate = intra_mask & pos_candidate
        intra_neg_candidate = intra_mask & neg_candidate
        cross_pos_candidate = cross_mask & pos_candidate
        cross_neg_candidate = cross_mask & neg_candidate

        pos_strength = sim_strength * score_closeness
        neg_strength = sim_strength * score_separation

        max_pairs = self.max_pairs_per_type
        pos_pairs = self._select_top_pairs(intra_pos_candidate, pos_strength, max_pairs)
        neg_pairs = self._select_top_pairs(intra_neg_candidate, neg_strength, max_pairs)
        cross_pos = self._select_top_pairs(cross_pos_candidate, pos_strength, max_pairs)
        cross_neg = self._select_top_pairs(cross_neg_candidate, neg_strength, max_pairs)

        batch_data.pair_counts = {
            "graphs": int(B),
            "valid_units": int(valid_unit_mask.sum().item()),
            "supervised_units": int(unit_score_sup_mask.sum().item()),
            "positive_units": int(((batch_data.region_score > 0) & unit_score_sup_mask).sum().item()),
            "vul_graphs": int((graph_labels == 1).sum().item()),
            "benign_graphs": int((graph_labels == 0).sum().item()),
            "candidate_intra_pos": int(intra_pos_candidate.sum().item()),
            "candidate_intra_neg": int(intra_neg_candidate.sum().item()),
            "candidate_cross_pos": int(cross_pos_candidate.sum().item()),
            "candidate_cross_neg": int(cross_neg_candidate.sum().item()),
            "selected_intra_pos": int(pos_pairs[0].numel()),
            "selected_intra_neg": int(neg_pairs[0].numel()),
            "selected_cross_pos": int(cross_pos[0].numel()),
            "selected_cross_neg": int(cross_neg[0].numel()),
            "max_pairs_per_type": int(max_pairs),
            "granularity": self.granularity,
        }

        selected_unit_count = int(batch_data.region_score.size(1))

        def flatten_pair(pair):
            src, dst = pair
            if src.numel() == 0 or dst.numel() == 0:
                empty = torch.empty(0, dtype=torch.long)
                return empty, empty
            src_flat = batch_indices[src] * selected_unit_count + region_indices[src]
            dst_flat = batch_indices[dst] * selected_unit_count + region_indices[dst]
            return src_flat.long(), dst_flat.long()

        pair_indices = {
            "intra_pos": flatten_pair(pos_pairs),
            "intra_neg": flatten_pair(neg_pairs),
            "cross_pos": flatten_pair(cross_pos),
            "cross_neg": flatten_pair(cross_neg),
        }
        return {"graph_data": batch_data, "pair_indices": pair_indices}

    def _empty_pair_counts(self, B, valid_mask, sup_mask, graph_labels):
        return {
            "graphs": int(B),
            "valid_units": int(valid_mask.sum().item()),
            "supervised_units": int(sup_mask.sum().item()),
            "positive_units": 0,
            "vul_graphs": int((graph_labels == 1).sum().item()),
            "benign_graphs": int((graph_labels == 0).sum().item()),
            "candidate_intra_pos": 0,
            "candidate_intra_neg": 0,
            "candidate_cross_pos": 0,
            "candidate_cross_neg": 0,
            "selected_intra_pos": 0,
            "selected_intra_neg": 0,
            "selected_cross_pos": 0,
            "selected_cross_neg": 0,
            "max_pairs_per_type": int(self.max_pairs_per_type),
            "granularity": self.granularity,
        }

    def _empty_contrastive_batch(self, batch_data):
        empty = torch.empty(0, dtype=torch.long)
        return {
            "graph_data": batch_data,
            "pair_indices": {
                "intra_pos": (empty, empty),
                "intra_neg": (empty, empty),
                "cross_pos": (empty, empty),
                "cross_neg": (empty, empty),
            },
        }

    def _select_top_pairs(self, candidate_mask, strength_matrix, max_pairs):
        src, dst = torch.where(candidate_mask)
        n = src.numel()
        if n == 0:
            empty = torch.empty(0, dtype=torch.long)
            return empty, empty
        pair_strength = strength_matrix[src, dst]
        if max_pairs is None or max_pairs <= 0 or n <= max_pairs:
            order = torch.argsort(pair_strength, descending=True)
        else:
            _, order = torch.topk(pair_strength, k=max_pairs, largest=True)
        return src[order], dst[order]

    def _build_unit_batch(self, samples, target_units=None, selection_mode="sequential", include_supervision=True):
        mode = (selection_mode or "sequential").lower()
        if self.granularity == "function":
            use_k = 1
        elif mode == "all":
            use_k = max((self._num_available_units(data) for data in samples), default=1)
        else:
            use_k = int(target_units) if target_units is not None else self.num_pretrain_units
            if use_k <= 0:
                raise ValueError("target_units must be positive for pretraining")
        d = self.emb_dim

        per_sample_units = []
        for data in samples:
            units = self._select_units(data, use_k, selection_mode, include_supervision=include_supervision)
            per_sample_units.append((data, units))

        max_unit_nodes = max([u["node_indices"].numel() for _, units in per_sample_units for u in units], default=1)
        max_unit_lines = max([u["line_indices"].numel() for _, units in per_sample_units for u in units], default=1)
        max_code_lines = max([u["code_emb"].size(0) for _, units in per_sample_units for u in units], default=1)
        max_k = max(len(data.all_edges_to_remove_list) for data, _ in per_sample_units)

        ast_x_list = []
        edge_index_list = []
        rest_ast_edge_index_list = []
        all_edges_to_remove_acc = [[] for _ in range(max_k)]
        all_file_name = []
        all_unit_edges = []
        region_data = defaultdict(list)
        semantic_embs = []
        structural_embs = []
        code_embs_by_sample = []
        node_offset = 0

        for data, units in per_sample_units:
            all_file_name.append(getattr(data, "file_name", "unknown"))
            ast_x_list.append(data.ast_x)
            edge_index_list.append(data.ast_edge_index + node_offset)
            rest_ast_edge_index_list.append(data.rest_ast_edge_index + node_offset)

            for layer_idx in range(max_k):
                if layer_idx < len(data.all_edges_to_remove_list):
                    all_edges_to_remove_acc[layer_idx].append(data.all_edges_to_remove_list[layer_idx] + node_offset)
                else:
                    all_edges_to_remove_acc[layer_idx].append(torch.empty((2, 0), dtype=torch.long))

            pack = self._process_units(
                units=units,
                node_offset=node_offset,
                target_units=use_k,
                max_nodes=max_unit_nodes,
                max_lines=max_unit_lines,
                feature_dim=d,
            )
            for kname, v in pack.items():
                region_data[kname].append(v)

            semantic_embs.append(self._pad_unit_embs([u["semantic_emb"] for u in units], use_k, d))
            structural_embs.append(self._pad_unit_embs([u["structural_emb"] for u in units], use_k, d))
            code_embs_by_sample.append([u["code_emb"] for u in units])
            all_unit_edges.append([u["edges"] for u in units])
            node_offset += data.ast_x.size(0)

        region_emb_data = self._process_unit_code_embeddings(code_embs_by_sample, use_k, max_code_lines, d)
        global_emb_data = self._process_global_embeddings([data.global_code_embedding for data, _ in per_sample_units])
        region_edges = self._process_unit_edges(all_unit_edges, use_k, max_unit_nodes)
        region_features = torch.stack(region_data["features"])
        ast_x = torch.cat(ast_x_list, dim=0)

        batch_data = Batch(
            ast_x=ast_x,
            num_nodes=ast_x.size(0),
            ast_edge_index=torch.cat(edge_index_list, dim=1),
            rest_ast_edge_index=torch.cat(rest_ast_edge_index_list, dim=1),
            all_edges_to_remove_tensors=self.all_edges_to_remove_tensor(all_edges_to_remove_acc),
            node_index_lists=torch.stack(region_data["nodes"]),
            region_line_numbers_lists=torch.stack(region_data["lines"]),
            region_score=torch.stack(region_data["scores"]),
            ast_batch=torch.cat([torch.full((x.size(0),), i, dtype=torch.long) for i, x in enumerate(ast_x_list)]),
            y=torch.cat([data.y for data, _ in per_sample_units]),
            region_code_embeddings=region_emb_data["region_embeddings"],
            global_code_embeddings=global_emb_data["global_embeddings"],
            region_emb_mask=region_emb_data["region_emb_mask"],
            global_emb_mask=global_emb_data["global_emb_mask"],
            region_features=region_features,
            region_edges=region_edges,
            region_semantic_emb=torch.stack([x["embeddings"] for x in semantic_embs]),
            region_semantic_emb_mask=torch.stack([x["mask"] for x in semantic_embs]),
            region_structural_emb=torch.stack([x["embeddings"] for x in structural_embs]),
            region_structural_emb_mask=torch.stack([x["mask"] for x in structural_embs]),
            file_name=all_file_name,
            granularity=self.granularity,
        )
        batch_data.num_graphs = batch_data.y.size(0)
        if not include_supervision:
            del batch_data.region_score
        return batch_data

    def _num_available_units(self, data):
        if self.granularity == "function":
            return 1
        if self.granularity == "line":
            candidates = self._line_candidates_from_nodes(data)
            if candidates:
                return len(candidates)
            if hasattr(data, "global_code_embedding"):
                return max(1, int(data.global_code_embedding.size(0)))
            return 1
        raise RuntimeError(f"Unsupported controlled granularity: {self.granularity}")

    def _select_units(self, data, target_k, selection_mode, include_supervision=True):
        if self.granularity == "function":
            return [self._make_function_unit(data, include_supervision=include_supervision)]

        if self.granularity == "line":
            return self._make_line_units(data, target_k, selection_mode, include_supervision=include_supervision)

        raise RuntimeError(f"Unsupported controlled granularity: {self.granularity}")

    def _make_function_unit(self, data, include_supervision=True):
        n_nodes = int(data.ast_x.size(0))
        node_indices = torch.arange(n_nodes, dtype=torch.long) if n_nodes > 0 else torch.zeros((1,), dtype=torch.long)
        features = data.ast_x.float() if n_nodes > 0 else torch.zeros((1, self.emb_dim))
        edges = data.ast_edge_index.long() if hasattr(data, "ast_edge_index") else torch.empty((2, 0), dtype=torch.long)
        code_emb = data.global_code_embedding.float()
        if code_emb.dim() != 2 or code_emb.size(0) == 0:
            code_emb = torch.zeros((1, self.emb_dim))
        line_indices = torch.arange(code_emb.size(0), dtype=torch.long)
        y = float(data.y.view(-1)[0].item()) if include_supervision else 0.0
        return {
            "node_indices": node_indices,
            "line_indices": line_indices,
            "score": torch.tensor(y, dtype=torch.float32),
            "features": features,
            "edges": edges,
            "code_emb": code_emb,
            "semantic_emb": self._masked_mean(code_emb),
            "structural_emb": features.mean(dim=0),
        }

    def _make_line_units(self, data, target_k, selection_mode, include_supervision=True):
        line_candidates = self._line_candidates_from_nodes(data)
        if not line_candidates:
            L = int(data.global_code_embedding.size(0)) if hasattr(data, "global_code_embedding") else 1
            line_candidates = list(range(1, max(1, L) + 1))

        selected_lines = self._select_line_candidates(data, line_candidates, target_k, selection_mode)
        units = []
        for src_line in selected_lines:
            node_indices = self._nodes_for_source_line(data, src_line)
            if node_indices.numel() == 0:
                node_indices = torch.zeros((1,), dtype=torch.long)
            features = data.ast_x[node_indices].float()
            edges = self._induced_subgraph_edges(data.ast_edge_index, node_indices)

            line0 = int(src_line) - 1
            if 0 <= line0 < data.global_code_embedding.size(0):
                code_emb = data.global_code_embedding[line0:line0 + 1].float()
            else:
                code_emb = torch.zeros((1, self.emb_dim))

            score = self._line_score(data, src_line) if include_supervision else 0.0
            units.append({
                "node_indices": node_indices.long(),
                "line_indices": torch.tensor([line0 if line0 >= 0 else -1], dtype=torch.long),
                "score": torch.tensor(score, dtype=torch.float32),
                "features": features,
                "edges": edges,
                "code_emb": code_emb,
                "semantic_emb": self._masked_mean(code_emb),
                "structural_emb": features.mean(dim=0),
            })
        return units

    def _source_to_model_line_indices(self, src_lines):
        src_lines = src_lines.view(-1).long()
        out = src_lines.clone()
        valid = out > 0
        out[valid] = out[valid] - 1
        out[~valid] = -1
        return out

    def _line_candidates_from_nodes(self, data):
        if hasattr(data, "node_line_numbers"):
            vals = data.node_line_numbers.view(-1).long().tolist()
            return sorted({int(x) for x in vals if int(x) > 0})
        lines = []
        if hasattr(data, "region_line_numbers_lists"):
            for t in data.region_line_numbers_lists:
                lines.extend([int(x) for x in t.view(-1).tolist() if int(x) > 0])
        return sorted(set(lines))

    def _nodes_for_source_line(self, data, src_line):
        src_line = int(src_line)
        if hasattr(data, "node_line_numbers"):
            mask = data.node_line_numbers.view(-1).long() == src_line
            idx = torch.where(mask)[0].long()
            if idx.numel() > 0:
                return idx
        nodes = []
        if hasattr(data, "region_line_numbers_lists") and hasattr(data, "node_index_lists"):
            for lines, node_idx in zip(data.region_line_numbers_lists, data.node_index_lists):
                if src_line in {int(x) for x in lines.view(-1).tolist()}:
                    nodes.extend([int(x) for x in node_idx.view(-1).tolist() if int(x) >= 0])
        return torch.tensor(sorted(set(nodes)), dtype=torch.long)

    def _line_score(self, data, src_line):
        y = int(data.y.view(-1)[0].item())
        if y == 0:
            return 0.0
        if hasattr(data, "vul_lines"):
            vul = {int(x) for x in data.vul_lines.view(-1).tolist() if int(x) > 0}
            return 1.0 if int(src_line) in vul else 0.0
        # Fallback: inherit the max score of regions covering this line.
        best = 0.0
        if hasattr(data, "region_line_numbers_lists") and hasattr(data, "region_score"):
            scores = data.region_score.view(-1)
            for i, lines in enumerate(data.region_line_numbers_lists):
                if int(src_line) in {int(x) for x in lines.view(-1).tolist()}:
                    if i < scores.numel():
                        best = max(best, float(scores[i].item()))
        return best

    def _select_line_candidates(self, data, line_candidates, target_k, selection_mode):
        items = sorted(set(int(x) for x in line_candidates if int(x) > 0))
        n = len(items)
        k = min(int(target_k), n)
        if k <= 0:
            return []
        if k >= n:
            return items

        mode = (selection_mode or "sequential").lower()
        if mode == "all":
            return items
        if mode == "score_topk":
            scored = [(self._line_score(data, line), line) for line in items]
            scored.sort(key=lambda x: (-float(x[0]), int(x[1])))
            return sorted(line for _, line in scored[:k])
        if mode == "sequential":
            return items[:k]
        if mode == "uniform_random":
            perm = torch.randperm(n)[:k].tolist()
            return sorted(items[i] for i in perm)
        if mode == "uniform_deterministic":
            rng = self._deterministic_rng(data, salt="line_uniform")
            shuffled = items.copy()
            rng.shuffle(shuffled)
            return sorted(shuffled[:k])
        if mode == "stratified_random":
            idx = self._stratified_sample(n, k, rng=None).tolist()
            return sorted(items[i] for i in idx)
        if mode == "stratified_deterministic":
            rng = self._deterministic_rng(data, salt="line_stratified")
            idx = self._stratified_sample(n, k, rng=rng).tolist()
            return sorted(items[i] for i in idx)
        if mode == "stratified_even":
            idx = self._stratified_sample(n, k, rng="center").tolist()
            return sorted(items[i] for i in idx)
        raise ValueError(f"Unsupported unit selection mode: {selection_mode}")

    def _stratified_sample(self, num_items, k, rng=None):
        if k >= num_items:
            return torch.arange(num_items, dtype=torch.long)
        selected = []
        for bucket_id in range(k):
            start = math.floor(bucket_id * num_items / k)
            end = math.floor((bucket_id + 1) * num_items / k)
            if end <= start:
                idx = min(start, num_items - 1)
            elif rng == "center":
                idx = (start + end - 1) // 2
            elif rng is None:
                idx = int(torch.randint(start, end, (1,)).item())
            else:
                idx = rng.randrange(start, end)
            selected.append(idx)
        return torch.tensor(sorted(set(selected)), dtype=torch.long)

    def _deterministic_rng(self, data, salt):
        file_name = str(getattr(data, "file_name", "unknown"))
        digest = hashlib.md5(f"{salt}:{file_name}".encode("utf-8")).hexdigest()
        offset = int(digest[:8], 16)
        return random.Random(self.seed + offset)

    def _induced_subgraph_edges(self, edge_index, nodes):
        nodes = nodes.view(-1).long()
        if nodes.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long)
        node_set = set(int(x) for x in nodes.tolist())
        mapping = {int(old): i for i, old in enumerate(nodes.tolist())}
        src, dst = edge_index
        kept = []
        for s, d in zip(src.tolist(), dst.tolist()):
            if int(s) in node_set and int(d) in node_set:
                kept.append([mapping[int(s)], mapping[int(d)]])
        if not kept:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(kept, dtype=torch.long).t().contiguous()

    def _masked_mean(self, emb):
        if emb.numel() == 0:
            return torch.zeros((self.emb_dim,), dtype=torch.float32)
        if emb.dim() == 1:
            return emb.float()
        mask = torch.norm(emb.float(), p=2, dim=-1) > 1e-8
        if mask.any():
            return emb.float()[mask].mean(dim=0)
        return emb.float().mean(dim=0)

    def _process_units(self, units, node_offset, target_units, max_nodes, max_lines, feature_dim):
        padded_nodes = []
        padded_lines = []
        padded_scores = []
        padded_features = []
        valid_mask = []
        for i in range(target_units):
            if i < len(units):
                u = units[i]
                node = u["node_indices"].long() + node_offset
                line = u["line_indices"].long()
                score = u["score"] if torch.is_tensor(u["score"]) else torch.tensor(u["score"], dtype=torch.float32)
                feat = u["features"].float()
                valid_mask.append(True)
            else:
                node = torch.full((max_nodes,), -1, dtype=torch.long)
                line = torch.full((max_lines,), -1, dtype=torch.long)
                score = torch.tensor(0.0)
                feat = torch.zeros((max_nodes, feature_dim))
                valid_mask.append(False)

            if node.size(0) < max_nodes:
                node = F.pad(node, (0, max_nodes - node.size(0)), value=-1)
            elif node.size(0) > max_nodes:
                node = node[:max_nodes]
            if line.size(0) < max_lines:
                line = F.pad(line, (0, max_lines - line.size(0)), value=-1)
            elif line.size(0) > max_lines:
                line = line[:max_lines]
            if feat.size(0) < max_nodes:
                feat = F.pad(feat, (0, 0, 0, max_nodes - feat.size(0)))
            elif feat.size(0) > max_nodes:
                feat = feat[:max_nodes]

            padded_nodes.append(node)
            padded_lines.append(line)
            padded_scores.append(score.float())
            padded_features.append(feat)

        return {
            "nodes": torch.stack(padded_nodes),
            "lines": torch.stack(padded_lines),
            "scores": torch.stack(padded_scores).float(),
            "features": torch.stack(padded_features),
            "valid": torch.tensor(valid_mask, dtype=torch.bool),
        }

    def _process_unit_code_embeddings(self, all_unit_embeddings, target_units, max_code_lines, emb_dim):
        padded_embeddings = []
        masks = []
        for units in all_unit_embeddings:
            unit_embs = []
            unit_masks = []
            for emb in units:
                emb = emb.float()
                if emb.dim() == 1:
                    emb = emb.view(1, -1)
                line_pad = max_code_lines - emb.size(0)
                unit_embs.append(F.pad(emb, (0, 0, 0, line_pad)))
                unit_masks.append(torch.cat([
                    torch.ones(emb.size(0), dtype=torch.bool),
                    torch.zeros(line_pad, dtype=torch.bool),
                ]))
            for _ in range(max(0, target_units - len(units))):
                unit_embs.append(torch.zeros((max_code_lines, emb_dim)))
                unit_masks.append(torch.zeros((max_code_lines,), dtype=torch.bool))
            padded_embeddings.append(torch.stack(unit_embs[:target_units]))
            masks.append(torch.stack(unit_masks[:target_units]))
        return {"region_embeddings": torch.stack(padded_embeddings), "region_emb_mask": torch.stack(masks)}

    def _process_global_embeddings(self, all_global_embeddings):
        max_lines = max(emb.size(0) for emb in all_global_embeddings)
        padded_embs = []
        masks = []
        for emb in all_global_embeddings:
            line_pad = max_lines - emb.size(0)
            padded_embs.append(F.pad(emb.float(), (0, 0, 0, line_pad), value=0))
            masks.append(torch.cat([
                torch.ones(emb.size(0), dtype=torch.bool),
                torch.zeros(line_pad, dtype=torch.bool),
            ]))
        return {"global_embeddings": torch.stack(padded_embs), "global_emb_mask": torch.stack(masks)}

    def _process_unit_edges(self, all_unit_edges, target_units, max_unit_nodes):
        batch_edges = []
        for batch_idx, unit_edges in enumerate(all_unit_edges):
            for unit_idx, edges in enumerate(unit_edges[:target_units]):
                offset = (target_units * batch_idx + unit_idx) * max_unit_nodes
                batch_edges.append(edges.long() + offset)
        return torch.cat(batch_edges, dim=1) if batch_edges else torch.empty((2, 0), dtype=torch.long)

    def _pad_unit_embs(self, embs, target_units, d):
        padded = []
        mask = []
        for emb in embs[:target_units]:
            padded.append(emb.float())
            mask.append(True)
        for _ in range(max(0, target_units - len(padded))):
            padded.append(torch.zeros((d,), dtype=torch.float32))
            mask.append(False)
        return {"embeddings": torch.stack(padded), "mask": torch.tensor(mask, dtype=torch.bool)}

    def all_edges_to_remove_tensor(self, all_edges_to_remove_list):
        tensors = []
        for edges_in_k in all_edges_to_remove_list:
            if edges_in_k:
                tensors.append(torch.cat(edges_in_k, dim=1))
            else:
                tensors.append(torch.empty((2, 0), dtype=torch.long))
        return tensors
