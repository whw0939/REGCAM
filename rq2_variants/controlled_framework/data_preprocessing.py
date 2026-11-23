import argparse
import json
import gc
import logging
import os
import shutil
import time
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import gensim
import numpy as np
import torch
from nltk.tokenize import RegexpTokenizer
from torch_geometric.data import Data
from tqdm import tqdm


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DatasetBuilder:
    def __init__(
        self,
        c_dir: str,
        js_dir: str,
        vul_lines_path: str,
        w2v_path: str,
        seed: int = 42,
        label_mode: str = "filename",
        max_saved_regions: int = 0,
        region_mode: str = "ast",
        shard_size: int = 512,
        overwrite: bool = False,
    ):
        """Build REGCAM graph data from C files and Joern JSON files.

        Candidate regions are derived from AST structure and source order.
        """
        c_regexp = (
            r"\w+|->|\+\+|--|<=|>=|==|!=|"
            r"<<|>>|&&|\|\||-=|\+=|\*=|/=|%=|"
            r"&=|<<=|>>=|\^=|\|=|::|"
            r"[!@#$%^&*()_+\-=\[\]{};\':\"\|,.<>/?]"
        )
        self.tokenizer = RegexpTokenizer(c_regexp)
        self.original_c = c_dir
        self.original_js = js_dir
        self.vul_lines = vul_lines_path
        self.w2v_path = w2v_path

        if label_mode not in {"filename", "vul_lines"}:
            raise ValueError(f"Unsupported label_mode: {label_mode}")
        self.label_mode = label_mode

        self.region_mode = region_mode.lower().strip()
        if self.region_mode != "ast":
            raise ValueError(
                "This preprocessor requires region_mode='ast'."
            )

        if not os.path.exists(self.w2v_path):
            raise FileNotFoundError(f"Word2Vec file not found: {self.w2v_path}")
        self.word_vectors = gensim.models.KeyedVectors.load(self.w2v_path, mmap="r")
        self.embedding_size = self.word_vectors.vector_size
        self.max_saved_regions = int(max_saved_regions)
        self.shard_size = int(shard_size)
        if self.shard_size <= 0:
            raise ValueError("shard_size must be positive")
        self.overwrite = bool(overwrite)

    def run(self):
        print(
            "Preprocessing dataset at:\n"
            f"  C dir:    {self.original_c}\n"
            f"  JSON dir: {self.original_js}\n"
            f"  Vul lines:{self.vul_lines}\n"
            f"  W2V:      {self.w2v_path}"
        )
        output_dir = getattr(self, "output_dir", ".")
        dataset_name = getattr(self, "dataset_name", "regcam_dataset")
        cache_dir = os.path.join(output_dir, dataset_name)
        self.build_sharded_dataset_cache(cache_dir)
        print(f"Done. Saved sharded cache to {cache_dir}")

    def _normalise_vulnerable_line_value(self, value):
        """Convert a vulnerable-line JSON value into a sorted list of positive line numbers."""
        if value is None:
            return []
        if isinstance(value, dict):
            for key in ("vulnerable_lines", "vul_lines", "lines", "line_numbers"):
                if key in value:
                    value = value[key]
                    break
            else:
                value = []
        if not isinstance(value, list):
            return []

        lines = []
        for item in value:
            try:
                line = int(item)
            except Exception:
                continue
            if line > 0:
                lines.append(line)
        return sorted(set(lines))

    def _load_vulnerable_lines(self):
        """Load vulnerable-line annotations with filename-normalized lookup keys.

        The source JSON is commonly keyed by filenames such as ``5_1.c``. Some
        datasets or helper scripts may instead use relative paths or stems. To
        keep preprocessing robust, we index each entry by basename, original key,
        and stem. Missing entries are interpreted as an empty line list, which is
        the expected behavior for benign samples.
        """
        with open(self.vul_lines, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if not isinstance(raw, dict):
            raise ValueError(f"Vulnerable-line annotation must be a JSON object: {self.vul_lines}")

        lookup = {}
        for key, value in raw.items():
            key_str = str(key)
            basename = os.path.basename(key_str)
            stem = os.path.splitext(basename)[0]
            lines = self._normalise_vulnerable_line_value(value)

            lookup[key_str] = lines
            lookup[basename] = lines
            lookup[stem] = lines

        return lookup

    def extract_vulnerable_lines(self, vul_lines_data, c_file: str):
        """Return vulnerable lines for a C file, or [] when no annotation exists."""
        basename = os.path.basename(str(c_file))
        stem = os.path.splitext(basename)[0]
        for key in (c_file, basename, stem):
            if key in vul_lines_data:
                return list(vul_lines_data[key])
        return []

    def _iter_c_files(self):
        return sorted(f for f in os.listdir(self.original_c) if f.endswith(".c"))

    def iter_torch_graphs(self):
        vul_lines_data = self._load_vulnerable_lines()
        error_log = []
        c_files = self._iter_c_files()

        for c_file in tqdm(c_files, desc="Processing C-JSON pairs"):
            try:
                sample_id = c_file.split(".")[0]
                js_file = f"{sample_id}.json"
                c_path = os.path.join(self.original_c, c_file)
                js_path = os.path.join(self.original_js, js_file)
                if not os.path.exists(js_path):
                    raise FileNotFoundError(f"Missing JSON file: {js_file}")

                vul_lines = self.extract_vulnerable_lines(vul_lines_data, c_file)
                label = int(len(vul_lines) > 0) if self.label_mode == "vul_lines" else None
                data = self.prepare_torch_graph(
                    js_path=js_path,
                    c_path=c_path,
                    vul_lines=vul_lines,
                    label=label,
                )
                yield c_file, data, None
            except Exception as exc:
                message = f"[{c_file}] preprocessing failed: {repr(exc)}"
                error_log.append(message)
                yield c_file, None, message

        if error_log:
            self._pending_error_log = error_log


    def _torch_save_atomic(self, obj: Any, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _get_sample_label(self, sample: Any) -> int:
        y = getattr(sample, "y", None)
        if y is None:
            return -1
        try:
            return int(y.view(-1)[0].item())
        except Exception:
            try:
                return int(y)
            except Exception:
                return -1

    def _sample_has_positive_region(self, sample: Any) -> bool:
        score = getattr(sample, "region_score", None)
        if score is None or not torch.is_tensor(score):
            return False
        try:
            return bool((score > 0).any().item())
        except Exception:
            return False

    def _write_shard(self, shard: Sequence[Any], output_dir: Path, shard_id: int) -> str:
        shard_name = f"shard_{shard_id:05d}.pt"
        self._torch_save_atomic(list(shard), output_dir / shard_name)
        return shard_name

    def build_sharded_dataset_cache(self, output_dir: str) -> None:
        """Preprocess data and write shard_XXXXX.pt plus meta.pt directly.

        This avoids materializing one large monolithic dataset file. The cache
        layout is compatible with ShardedGraphDataset in data_loading.py:

            output_dir/
              meta.pt
              manifest.json
              shard_00000.pt
              shard_00001.pt
              ...
        """
        output_path = Path(output_dir)
        if output_path.exists():
            if not self.overwrite:
                raise FileExistsError(
                    f"Output sharded-cache directory already exists: {output_path}. "
                    "Use --overwrite to replace it."
                )
            shutil.rmtree(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        started_at = time.time()
        labels: List[int] = []
        has_pos_region: List[bool] = []
        file_names: List[str] = []
        shard_files: List[str] = []
        shard_sizes: List[int] = []
        errors: List[str] = []

        shard: List[Any] = []
        shard_id = 0
        total_seen = 0
        total_saved = 0

        for c_file, sample, error in self.iter_torch_graphs():
            total_seen += 1
            if error is not None:
                errors.append(error)
                continue
            if sample is None:
                continue

            shard.append(sample)
            labels.append(self._get_sample_label(sample))
            has_pos_region.append(self._sample_has_positive_region(sample))
            file_names.append(str(getattr(sample, "file_name", c_file)))
            total_saved += 1

            if len(shard) >= self.shard_size:
                shard_name = self._write_shard(shard, output_path, shard_id)
                shard_files.append(shard_name)
                shard_sizes.append(len(shard))
                shard.clear()
                shard_id += 1
                gc.collect()

        if shard:
            shard_name = self._write_shard(shard, output_path, shard_id)
            shard_files.append(shard_name)
            shard_sizes.append(len(shard))
            shard.clear()

        if errors:
            self._save_error_log(errors, output_path / "data_preprocess_errors.log")

        if total_saved == 0:
            preview = "\n".join(errors[:10]) if errors else "No detailed preprocessing errors were captured."
            raise RuntimeError(
                "No samples were successfully preprocessed. "
                f"See {output_path / 'data_preprocess_errors.log'} for the full error log. "
                f"First errors:\n{preview}"
            )

        elapsed = time.time() - started_at
        meta: Dict[str, Any] = {
            "format": "regcam_sharded_graph_dataset",
            "version": 2,
            "dataset_name": getattr(self, "dataset_name", "regcam_dataset"),
            "label_mode": self.label_mode,
            "region_mode": self.region_mode,
            "max_saved_regions": self.max_saved_regions,
            "num_samples": total_saved,
            "num_input_files": total_seen,
            "num_failed_files": len(errors),
            "shard_size": self.shard_size,
            "shard_files": shard_files,
            "shard_sizes": shard_sizes,
            "labels": labels,
            "has_pos_region": has_pos_region,
            "file_names": file_names,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": elapsed,
        }
        self._torch_save_atomic(meta, output_path / "meta.pt")

        manifest = {
            "format": meta["format"],
            "version": meta["version"],
            "dataset_name": meta["dataset_name"],
            "num_samples": total_saved,
            "num_input_files": total_seen,
            "num_failed_files": len(errors),
            "num_shards": len(shard_files),
            "shard_size": self.shard_size,
            "class_counts": {
                "0": int(sum(1 for y in labels if int(y) == 0)),
                "1": int(sum(1 for y in labels if int(y) == 1)),
                "unknown": int(sum(1 for y in labels if int(y) not in (0, 1))),
            },
            "samples_with_positive_region": int(sum(1 for x in has_pos_region if x)),
        }
        with (output_path / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print(f"[preprocess] wrote sharded cache: {output_path}", flush=True)
        print(f"[preprocess] samples={total_saved}, shards={len(shard_files)}, failed={len(errors)}", flush=True)
        print(f"[preprocess] elapsed={elapsed / 60:.1f} min", flush=True)

    def _save_error_log(self, error_log: List[str], path: Path = None):
        if not error_log:
            return
        if path is None:
            path = Path("data_preprocess_errors.log")
        else:
            path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.write("\n".join(error_log))
        logger.warning("Encountered %d preprocessing errors; see %s", len(error_log), path)

    def prepare_torch_graph(self, js_path: str, c_path: str, vul_lines: List[int], label: int = None) -> Data:
        with open(js_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)
        file_name = os.path.basename(js_path)

        ast_nodes = json_data["ast_nodes"]
        ast_edges = json_data["ast_edges"]
        ast_nodes, ast_edges = self.filter_nodes(ast_nodes, ast_edges)
        ast_nodes_dict = {node["id"]: node for node in ast_nodes}

        adjacency_map = defaultdict(list)
        for parent, child in ast_edges:
            adjacency_map[parent].append(child)

        regions = self.build_regions_by_ast(ast_nodes, ast_nodes_dict, adjacency_map)
        region_count = len(regions)

        all_regions = self._select_saved_regions(list(regions), self.max_saved_regions)
        for region in all_regions:
            region_lines = self.line_number_extract(ast_nodes_dict, [region["nodes"]])[0]
            region["lines"] = region_lines
            region["score"] = self.region_quality_evaluation(region, vul_lines)
        if len(all_regions) == 0 or region_count == 0:
            raise JoernError("No candidate regions were constructed")

        all_nodes_index_lists = [region["nodes"] for region in all_regions]
        normalized_node_index_lists = self.normalize_lists(ast_nodes, all_nodes_index_lists)
        normalized_node_index_lists_tensors = [torch.tensor(x, dtype=torch.long) for x in normalized_node_index_lists]

        all_score_lists = [region["score"] for region in all_regions]
        all_score_lists_tensor = torch.tensor(all_score_lists, dtype=torch.float32)
        score_sorted_region_indices = torch.argsort(all_score_lists_tensor, descending=True)
        positive_region_mask = all_score_lists_tensor > 0

        all_region_line_numbers = self.line_number_extract(ast_nodes_dict, all_nodes_index_lists)
        region_line_numbers_lists_tensors = [torch.tensor(x, dtype=torch.long) for x in all_region_line_numbers]

        region_code_snippets = self.extract_code_snippets(c_path, all_region_line_numbers)
        region_code_embeddings_lists = self.code_snippets_embedding(region_code_snippets)
        global_code_embeddings = self.global_code_embedding(c_path)

        rest_ast_edges, all_edges_to_remove = self.simplify_ast_iteratively(ast_nodes, ast_edges)
        normalized_ast_edges = self.normalize_graph(ast_nodes, ast_edges)
        normalized_rest_ast_edges = self.normalize_graph(ast_nodes, rest_ast_edges)
        normalized_all_edges_to_remove = self.normalized_edges(ast_nodes, all_edges_to_remove)

        ast_x = self.generate_node_embeddings(ast_nodes, "AST")
        ast_edge_index = (
            torch.tensor(normalized_ast_edges, dtype=torch.long).t().contiguous()
            if normalized_ast_edges else torch.empty((2, 0), dtype=torch.long)
        )
        subgraphs = self.extract_region_feature(normalized_node_index_lists_tensors, ast_x, ast_edge_index)

        all_edges_to_remove_list = [
            torch.tensor(edges, dtype=torch.long).t().contiguous()
            if edges else torch.empty((2, 0), dtype=torch.long)
            for edges in normalized_all_edges_to_remove
        ]
        rest_ast_edge_index = (
            torch.tensor(normalized_rest_ast_edges, dtype=torch.long).t().contiguous()
            if normalized_rest_ast_edges else torch.empty((2, 0), dtype=torch.long)
        )

        region_features_list = []
        region_nodes_list = []
        region_edges_list = []
        for region in subgraphs:
            region_features_list.append(region["features"])
            region_nodes_list.append(region["nodes"])
            region_edges_list.append(region["edges"])

        # Line metadata for the controlled granularity variants.
        node_line_numbers = torch.tensor([
            int(node.get("lineNumber", -1))
            if str(node.get("lineNumber", "")).lstrip("-").isdigit()
            else -1
            for node in ast_nodes
        ], dtype=torch.long)
        vul_lines_tensor = torch.tensor(
            sorted({int(x) for x in vul_lines if int(x) > 0}),
            dtype=torch.long,
        )

        data = Data(
            ast_x=ast_x,
            num_nodes=ast_x.size(0),
            region_code_embeddings_lists=region_code_embeddings_lists,
            global_code_embedding=global_code_embeddings,
            region_features=region_features_list,
            region_nodes=region_nodes_list,
            region_edges=region_edges_list,
            node_index_lists=normalized_node_index_lists_tensors,
            region_line_numbers_lists=region_line_numbers_lists_tensors,
            ast_edge_index=ast_edge_index,
            all_edges_to_remove_list=all_edges_to_remove_list,
            rest_ast_edge_index=rest_ast_edge_index,
            y=torch.tensor([self.get_target(file_name) if label is None else label], dtype=torch.long),
            region_score=all_score_lists_tensor,
            score_sorted_region_indices=score_sorted_region_indices,
            positive_region_mask=positive_region_mask,
            node_line_numbers=node_line_numbers,
            vul_lines=vul_lines_tensor,
            region_mode=self.region_mode,
            file_name=file_name[:-5],
        )
        data.region_semantic_emb = torch.stack(self._get_overall_emb(data.region_code_embeddings_lists))
        data.region_structural_emb = torch.stack(self._get_overall_emb(data.region_features))
        return data

    def _select_saved_regions(self, regions, max_saved_regions):
        if max_saved_regions is None or max_saved_regions <= 0 or len(regions) <= max_saved_regions:
            return list(regions)

        selected = self._stratified_index_sample(list(range(len(regions))), max_saved_regions)
        return [regions[i] for i in selected]

    def _stratified_index_sample(self, indices, k):
        if k <= 0 or not indices:
            return []
        if len(indices) <= k:
            return list(indices)
        n = len(indices)
        return [indices[min(n - 1, (2 * bucket + 1) * n // (2 * k))]
                for bucket in range(k)]

    def build_regions_by_ast(self, ast_nodes, ast_nodes_dict, adjacency_map):
        """Partition the filtered AST into source-ordered candidate regions."""
        if not ast_nodes:
            return []

        node_ids = set(ast_nodes_dict)
        source_pos = {node["id"]: pos for pos, node in enumerate(ast_nodes)}

        def valid_int(raw):
            try:
                value = int(raw)
                return value if value >= 0 else None
            except (ValueError, TypeError):
                return None

        def node_label(nid):
            return str(ast_nodes_dict[nid].get("_label", "")).upper()

        def source_key(nid):
            node = ast_nodes_dict[nid]
            line = valid_int(node.get("lineNumber"))
            col = valid_int(node.get("columnNumber"))
            order = valid_int(node.get("order"))
            # Joern's AST child 'order' is the strongest sibling-order hint.
            # For JSON without it, use source coordinates and original order.
            if order is not None:
                return (0, order, line if line is not None else 10**9,
                        col if col is not None else 10**9, source_pos[nid])
            return (1, line if line is not None else 10**9,
                    col if col is not None else 10**9, source_pos[nid], nid)

        ordered_children = {}
        has_parent = set()
        method_header_labels = {
            "METHOD", "METHOD_PARAMETER_IN", "METHOD_PARAMETER_OUT", "METHOD_RETURN",
        }
        for parent in node_ids:
            children = [child for child in adjacency_map.get(parent, [])
                        if child in node_ids and child != parent]
            children = list(dict.fromkeys(children))
            children = sorted(children, key=source_key)
            if node_label(parent) == "METHOD":
                # Joern may put METHOD_RETURN after the body in AST order even
                # though it describes the function signature at line 1.
                metadata = [child for child in children
                            if node_label(child) in method_header_labels]
                body = [child for child in children
                        if node_label(child) not in method_header_labels]
                children = metadata + body
            ordered_children[parent] = children
            has_parent.update(children)

        def global_source_key(nid):
            # The AST 'order' attribute is local to siblings, not a global
            # source position; do not use it to compare different roots.
            node = ast_nodes_dict[nid]
            line = valid_int(node.get("lineNumber"))
            col = valid_int(node.get("columnNumber"))
            return (line if line is not None and line > 0 else 10**9,
                    col if col is not None else 10**9, source_pos[nid])

        # A filtered AST may be a forest because its synthetic wrapper nodes
        # have been removed. Visit every remaining component without changing
        # the established filter_nodes() semantics.
        roots = sorted(node_ids - has_parent, key=global_source_key)
        regions = []
        pending = []
        visited = set()

        def flush(force=False):
            """Finish a contiguous run; let header-only anchors join its successor."""
            if not pending:
                return
            if not force and all(node_label(nid) in method_header_labels | {"BLOCK"}
                                     for nid in pending):
                return
            nodes = sorted(set(pending))
            pending.clear()
            lines = self.line_number_extract(ast_nodes_dict, [nodes])[0]
            clean_lines = sorted({int(x) for x in lines if int(x) > 0})
            if not clean_lines:
                # Unlocated syntax metadata is not an independent code region.
                # Preserve its graph node in the preceding region if possible.
                if regions:
                    regions[-1]["nodes"] = sorted(set(regions[-1]["nodes"] + nodes))
                return
            regions.append({
                "nodes": nodes,
                "lines": clean_lines,
                "seed_id": None,
                "seed_type": "AST",
                "seed_code": "",
            })

        def walk(nid, context="basic"):
            if nid in visited or nid not in node_ids:
                return
            label = node_label(nid)

            if label == "CONTROL_STRUCTURE":
                # Separate the basic run before the control, the control body,
                # and the following basic run.  A nested control also breaks
                # its enclosing control's run.
                flush()
                visited.add(nid)
                pending.append(nid)
                branch_count = 0
                for child in ordered_children[nid]:
                    if node_label(child) == "BLOCK":
                        if branch_count:
                            flush(force=True)  # e.g., else branch
                        branch_count += 1
                    walk(child, context="control")
                flush(force=True)
                return

            if label in {"METHOD", "BLOCK"} and context == "basic":
                # Keep a function/block header with its first basic-body run;
                # start a new run when a new block follows real statements.
                flush()

            visited.add(nid)
            pending.append(nid)
            for child in ordered_children[nid]:
                walk(child, context=context)

        for root in roots:
            walk(root)
            flush(force=True)
        # Malformed ASTs may have unreachable/cyclic pieces; preserve all
        # unvisited nodes in deterministic source order, too.
        for nid in sorted(node_ids - visited, key=global_source_key):
            walk(nid)
            flush(force=True)

        return regions

    def deduplicate_nested_list(self, nested_list):
        seen = {}
        for sublist in nested_list:
            key = tuple(sorted(sublist))
            if key not in seen:
                seen[key] = list(sorted(sublist))
        return list(seen.values())

    def _get_overall_emb(self, emb_list):
        overall_embs = []
        for emb in emb_list:
            if emb is None or emb.numel() == 0:
                overall_embs.append(torch.zeros(self.embedding_size, dtype=torch.float32))
            else:
                overall_embs.append(torch.mean(emb.float(), dim=0))
        return overall_embs

    def extract_region_feature(self, node_index_lists, node_features, edge_index):
        subgraphs = []
        for node_indices in node_index_lists:
            node_set = set(node_indices.tolist())
            sub_edges = []
            for i in range(edge_index.size(1)):
                src, dst = edge_index[:, i].tolist()
                if src in node_set and dst in node_set:
                    sub_edges.append([src, dst])
            old_to_new = {old: new for new, old in enumerate(node_indices.tolist())}
            if sub_edges:
                sub_edges = torch.tensor(
                    [[old_to_new[src], old_to_new[dst]] for src, dst in sub_edges],
                    dtype=torch.long,
                ).t().contiguous()
            else:
                sub_edges = torch.empty((2, 0), dtype=torch.long)
            subgraphs.append({
                "features": node_features[node_indices],
                "nodes": node_indices,
                "edges": sub_edges,
            })
        return subgraphs

    def global_code_embedding(self, c_path):
        with open(c_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        embeddings = []
        for line in lines:
            tokens = self.tokenizer.tokenize(line.replace("\t", " "))
            vecs = [self.word_vectors[t] for t in tokens if t in self.word_vectors]
            if vecs:
                emb = np.mean(vecs, axis=0)
            else:
                emb = np.zeros(self.embedding_size, dtype=np.float32)
            embeddings.append(torch.tensor(emb, dtype=torch.float32))
        if not embeddings:
            embeddings.append(torch.zeros(self.embedding_size, dtype=torch.float32))
        return torch.stack(embeddings)

    def code_snippets_embedding(self, region_code_snippets):
        region_embeddings = []
        for snippet in region_code_snippets:
            line_embeddings = []
            for line in snippet:
                tokens = self.tokenizer.tokenize(line.replace("\t", " "))
                vecs = [self.word_vectors[t] for t in tokens if t in self.word_vectors]
                if vecs:
                    emb = np.mean(vecs, axis=0)
                else:
                    emb = np.zeros(self.embedding_size, dtype=np.float32)
                line_embeddings.append(torch.tensor(emb, dtype=torch.float32))
            if not line_embeddings:
                line_embeddings.append(torch.zeros(self.embedding_size, dtype=torch.float32))
            region_embeddings.append(torch.stack(line_embeddings))
        return region_embeddings

    def extract_code_snippets(self, c_path, region_line_numbers):
        with open(c_path, "r", encoding="utf-8", errors="ignore") as f:
            code_lines = f.readlines()
        snippets = []
        for lines in region_line_numbers:
            snippet = []
            for line_num in lines:
                try:
                    idx = int(line_num) - 1
                except Exception:
                    continue
                if 0 <= idx < len(code_lines):
                    snippet.append(code_lines[idx])
            snippets.append(snippet)
        return snippets

    def region_quality_evaluation(self, region, vul_lines):
        region_lines = {int(line) for line in region.get("lines", []) if line is not None and int(line) > 0}
        vul_line_set = {int(line) for line in vul_lines if line is not None and int(line) > 0}
        if not region_lines or not vul_line_set:
            return 0.0
        return float(len(region_lines & vul_line_set) / (len(region_lines) + 1e-8))

    def normalized_edges(self, nodes, edges):
        return [self.normalize_graph(nodes, edge) for edge in edges]

    def line_number_extract(self, ast_nodes_dict, node_index_lists):
        region_line_numbers = []
        for region in node_index_lists:
            line_set = set()
            for node_id in region:
                node = ast_nodes_dict.get(int(node_id))
                if node:
                    try:
                        line_number = int(node.get("lineNumber", 0))
                    except Exception:
                        line_number = 0
                    if line_number > 0:
                        line_set.add(line_number)
            region_line_numbers.append(sorted(line_set))
        return region_line_numbers

    def filter_nodes(self, ast_nodes, ast_edges):
        if not ast_nodes:
            return ast_nodes, ast_edges
        node_ids = {node["id"] for node in ast_nodes}
        root_node_id = min(node_ids)
        nodes_to_remove = {root_node_id}
        children = [edge[1] for edge in ast_edges if edge[0] == root_node_id]
        nodes_to_remove.update(children[:2])
        filtered_nodes = [node for node in ast_nodes if node["id"] not in nodes_to_remove]
        filtered_edges = [edge for edge in ast_edges if edge[0] not in nodes_to_remove and edge[1] not in nodes_to_remove]
        return filtered_nodes, filtered_edges

    def normalize_lists(self, nodes, node_index_lists):
        old_to_new_id_dict = {node["id"]: new_id for new_id, node in enumerate(nodes)}
        return [[old_to_new_id_dict[node_id] for node_id in sublist if node_id in old_to_new_id_dict] for sublist in node_index_lists]

    def generate_node_embeddings(self, nodes, graph_type):
        node_embedding_dict = {}
        for n in nodes:
            code = str(n.get("code", "")).replace("\t", " ")
            tokens = self.tokenizer.tokenize(code)
            vecs = [self.word_vectors[t] for t in tokens if t in self.word_vectors]
            if vecs:
                code_embedding = np.mean(vecs, axis=0)
            else:
                code_embedding = np.zeros(self.embedding_size, dtype=np.float32)
            node_embedding_dict[n["id"]] = code_embedding
        node_embeddings = np.array([node_embedding_dict[node["id"]] for node in nodes], dtype=np.float32)
        return torch.tensor(node_embeddings, dtype=torch.float)

    def normalize_graph(self, nodes, edges):
        old_to_new_id_dict = {node["id"]: new_id for new_id, node in enumerate(nodes)}
        normalized = []
        for edge in edges:
            if edge[0] in old_to_new_id_dict and edge[1] in old_to_new_id_dict:
                normalized.append([old_to_new_id_dict[edge[0]], old_to_new_id_dict[edge[1]]])
        return normalized

    def simplify_ast_iteratively(self, ast_nodes, ast_edges):
        node_id_to_label = {node["id"]: node.get("_label", "") for node in ast_nodes}
        stop_node_types = {"METHOD", "BLOCK", "CONTROL_STRUCTURE"}
        all_parents = {edge[0] for edge in ast_edges}
        all_edges_to_remove = []

        while True:
            current_leaf_nodes = [node_id for node_id in node_id_to_label if node_id not in all_parents]
            nodes_to_remove = set()
            edges_to_remove = set()
            for leaf in current_leaf_nodes:
                parent_edges = [edge for edge in ast_edges if edge[1] == leaf]
                if not parent_edges:
                    continue
                if node_id_to_label.get(leaf) in stop_node_types:
                    continue
                nodes_to_remove.add(leaf)
                edges_to_remove.add(tuple(parent_edges[0]))
            if not nodes_to_remove:
                break
            all_edges_to_remove.append(edges_to_remove)
            ast_edges = [edge for edge in ast_edges if tuple(edge) not in edges_to_remove]
            ast_nodes = [node for node in ast_nodes if node["id"] not in nodes_to_remove]
            all_parents = {edge[0] for edge in ast_edges}
        return ast_edges, all_edges_to_remove

    def get_target(self, file_name: str) -> int:
        target_str = file_name.split("_")[1]
        non_num = re.compile(r"[^\d]")
        return int(non_num.sub("", target_str))



class JoernError(Exception):
    pass


warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*empty slice.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value encountered in.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*Degrees of freedom.*")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess a REGCAM dataset with syntax-guided AST candidate regions."
    )
    parser.add_argument("--c_dir", type=str, required=True, help="Directory containing .c files")
    parser.add_argument("--js_dir", type=str, required=True, help="Directory containing Joern JSON files")
    parser.add_argument("--vul_lines", type=str, required=True, help="JSON file with vulnerable-line annotations")
    parser.add_argument("--w2v_path", type=str, required=True, help="Word2Vec keyed-vector file")
    parser.add_argument("--dataset_name", type=str, required=True, help="Output dataset name, e.g., FFmpeg+Qemu")
    parser.add_argument("--label_mode", type=str, default="filename", choices=["filename", "vul_lines"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--shard_size", type=int, default=512, help="Number of graph samples per shard.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output cache directory.")
    parser.add_argument(
        "--max_saved_regions",
        type=int,
        default=0,
        help="Maximum number of saved regions per sample. 0 means save all regions.",
    )
    args = parser.parse_args()

    builder = DatasetBuilder(
        c_dir=args.c_dir,
        js_dir=args.js_dir,
        vul_lines_path=args.vul_lines,
        w2v_path=args.w2v_path,
        seed=args.seed,
        label_mode=args.label_mode,
        max_saved_regions=args.max_saved_regions,
        region_mode="ast",
        shard_size=args.shard_size,
        overwrite=args.overwrite,
    )
    builder.dataset_name = args.dataset_name
    builder.output_dir = args.output_dir
    builder.run()
