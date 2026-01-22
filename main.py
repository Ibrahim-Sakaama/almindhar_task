import argparse
import json
from pathlib import Path

from src.ingest import ingest_pdfs
from src.query import answer_query


def cmd_ingest(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = ingest_pdfs(data_dir=data_dir, out_dir=out_dir)
    print(json.dumps(result, indent=2))


def cmd_query(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    response = answer_query(
        query=args.query,
        out_dir=out_dir,
        top_k=args.top_k,
        threshold=args.threshold,
    )
    print(json.dumps(response, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="almindhar-kb",
        description="Offline diagnostic assistant: ingest manuals + query with citations",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Parse PDFs, extract KB, build retrieval index")
    p_ing.add_argument("--data-dir", type=str, default="data", help="Folder containing PDFs")
    p_ing.add_argument("--out-dir", type=str, default="index", help="Where to store built artifacts")
    p_ing.set_defaults(func=cmd_ingest)

    p_q = sub.add_parser("query", help="Query the KB and output a JSON answer")
    p_q.add_argument("query", type=str, help="Technician query (symptoms, model, optional error code)")
    p_q.add_argument("--out-dir", type=str, default="index", help="Where ingestion artifacts are stored")
    p_q.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    p_q.add_argument("--threshold", type=float, default=0.28, help="Similarity threshold for non-fallback")
    p_q.set_defaults(func=cmd_query)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
