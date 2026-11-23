import argparse
import inspect
import json
import random
from pathlib import Path
from typing import Iterable, List

import gensim
from nltk.tokenize import RegexpTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Word2Vec embeddings from REGCAM Joern JSON files."
    )
    parser.add_argument(
        "--mode",
        choices=["single", "multi"],
        required=True,
        help="Input mode: single uses --input-dir; multi uses --input-dirs.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input JSON directory for single mode.",
    )
    parser.add_argument(
        "--input-dirs",
        type=str,
        nargs="+",
        default=None,
        help="Input JSON directories for multi mode.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for the Word2Vec model and keyed vectors.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="word2vec.model",
        help="Filename for the full gensim Word2Vec model.",
    )
    parser.add_argument(
        "--wv-name",
        type=str,
        default="wordvectors.kv",
        help="Filename for the saved keyed vectors used by preprocessing.",
    )
    parser.add_argument("--vector-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker threads. Use 1 for deterministic artifact runs.",
    )
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--sg", type=int, choices=[0, 1], default=1, help="1=skip-gram, 0=CBOW.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gensim-version",
        choices=["auto", "3", "4"],
        default="auto",
        help=(
            "Gensim compatibility mode. Default auto detects whether Word2Vec "
            "expects vector_size/epochs or size/iter."
        ),
    )
    parser.add_argument(
        "--gensim3",
        action="store_true",
        help="Deprecated compatibility alias for --gensim-version 3.",
    )
    return parser.parse_args()


def get_input_dirs(args: argparse.Namespace) -> List[Path]:
    if args.mode == "single":
        if not args.input_dir:
            raise ValueError("single mode requires --input-dir")
        return [Path(args.input_dir)]

    if args.mode == "multi":
        if not args.input_dirs:
            raise ValueError("multi mode requires --input-dirs")
        return [Path(p) for p in args.input_dirs]

    raise ValueError(f"Unsupported mode: {args.mode}")


def collect_json_files(input_dirs: Iterable[Path]) -> List[Path]:
    json_files: List[Path] = []
    for input_dir in input_dirs:
        if not input_dir.is_dir():
            print(f"[warn] input directory does not exist; skip: {input_dir}")
            continue
        json_files.extend(sorted(input_dir.rglob("*.json")))
    return sorted(json_files)


def build_tokenizer() -> RegexpTokenizer:
    c_regexp = (
        r"\w+|->|\+\+|--|<=|>=|==|!=|"
        r"<<|>>|&&|\|\||-=|\+=|\*=|/=|%=|"
        r"&=|<<=|>>=|\^=|\|=|::|"
        r"[!@#$%^&*()_+\-=\[\]{};':\"\|,.<>/?]"
    )
    return RegexpTokenizer(c_regexp)


def build_corpus(json_paths: Iterable[Path], tokenizer: RegexpTokenizer) -> List[List[str]]:
    corpus: List[List[str]] = []
    malformed = 0

    for path in json_paths:
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            malformed += 1
            print(f"[warn] malformed JSON; skip: {path}")
            continue
        except Exception as exc:
            print(f"[warn] failed to read {path}: {exc}")
            continue

        for node in data.get("ast_nodes", []):
            code = str(node.get("code", ""))
            if not code:
                continue
            tokens = tokenizer.tokenize(code)
            if tokens:
                corpus.append(tokens)

    if malformed:
        print(f"[summary] malformed JSON files skipped: {malformed}")
    return corpus


def _detect_gensim_major(args: argparse.Namespace) -> int:
    """Return 3 or 4 for the installed gensim Word2Vec constructor style."""
    if getattr(args, "gensim3", False):
        return 3
    if args.gensim_version in {"3", "4"}:
        return int(args.gensim_version)

    try:
        params = inspect.signature(gensim.models.Word2Vec.__init__).parameters
        if "vector_size" in params:
            return 4
        if "size" in params:
            return 3
    except Exception:
        pass

    version = str(getattr(gensim, "__version__", ""))
    major = version.split(".", 1)[0]
    if major.isdigit():
        return 4 if int(major) >= 4 else 3

    # Safer fallback for older research environments.
    return 3


def train_word2vec(corpus: List[List[str]], args: argparse.Namespace) -> gensim.models.Word2Vec:
    random.seed(args.seed)

    common_kwargs = dict(
        min_count=args.min_count,
        workers=args.workers,
        window=args.window,
        sg=args.sg,
        seed=args.seed,
    )

    gensim_major = _detect_gensim_major(args)
    print(f"[config] gensim version: {getattr(gensim, '__version__', 'unknown')}")
    print(f"[config] Word2Vec compatibility mode: gensim {gensim_major}.x")

    if gensim_major >= 4:
        return gensim.models.Word2Vec(
            sentences=corpus,
            vector_size=args.vector_size,
            epochs=args.epochs,
            **common_kwargs,
        )

    return gensim.models.Word2Vec(
        sentences=corpus,
        size=args.vector_size,
        iter=args.epochs,
        **common_kwargs,
    )


def main() -> int:
    args = parse_args()
    input_dirs = get_input_dirs(args)

    print("[config] input directories:")
    for input_dir in input_dirs:
        print(f"  - {input_dir}")

    json_paths = collect_json_files(input_dirs)
    print(f"[summary] JSON files found: {len(json_paths)}")

    tokenizer = build_tokenizer()
    corpus = build_corpus(json_paths, tokenizer)
    print(f"[summary] tokenized training samples: {len(corpus)}")

    if not corpus:
        print("[error] empty corpus; stop.")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = train_word2vec(corpus, args)

    model_path = output_dir / args.model_name
    wv_path = output_dir / args.wv_name
    model.save(str(model_path))
    model.wv.save(str(wv_path))

    print(f"[done] model saved: {model_path}")
    print(f"[done] keyed vectors saved: {wv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
