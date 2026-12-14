"""CLI for indexing and querying the AeroVantage X9 Technical Manual RAG assistant."""

from __future__ import annotations

import argparse
import json
import sys

from aerovantage_rag.config import get_settings
from aerovantage_rag.ingestion import load_and_chunk_pdf
from aerovantage_rag.pipeline import answer, build_index


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    result = build_index(rebuild=args.rebuild, settings=settings)
    print(
        json.dumps(
            {
                "collection_name": result.collection_name,
                "chunk_count": result.chunk_count,
                "pdf_sha256": result.pdf_sha256,
                "rebuilt": result.rebuilt,
                "chroma_dir": str(settings.chroma_dir),
            },
            indent=2,
        )
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    response = answer(args.question)
    print(json.dumps(response, indent=2, ensure_ascii=False))
    return 0


def _cmd_interactive(_args: argparse.Namespace) -> int:
    print("AeroVantage X9 Technical Manual Assistant (type 'exit' or 'quit' to stop)")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        response = answer(question)
        print(json.dumps(response, indent=2, ensure_ascii=False))
    return 0


def _cmd_inspect_chunks(args: argparse.Namespace) -> int:
    settings = get_settings()
    docs = load_and_chunk_pdf(
        settings.pdf_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    filtered = [
        doc
        for doc in docs
        if (args.page is None or doc.metadata.get("page") == args.page)
        and (not args.non_boilerplate or not doc.metadata.get("is_boilerplate"))
    ]
    for doc in filtered:
        print(f"=== {doc.metadata['chunk_id']} (page={doc.metadata['page']}, boilerplate={doc.metadata['is_boilerplate']}) ===")
        print(doc.page_content)
        print()
    print(f"Total displayed chunks: {len(filtered)} (of {len(docs)} total)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AeroVantage X9 Industrial Drone Technical Manual RAG Assistant"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Build or refresh the ChromaDB index")
    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force deleting and re-embedding the Chroma collection",
    )
    ingest_parser.set_defaults(func=_cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a single question against the manual")
    ask_parser.add_argument("question", help="Question to answer from the manual")
    ask_parser.set_defaults(func=_cmd_ask)

    interactive_parser = subparsers.add_parser(
        "interactive", help="Start an interactive Q&A session"
    )
    interactive_parser.set_defaults(func=_cmd_interactive)

    inspect_parser = subparsers.add_parser(
        "inspect-chunks", help="Inspect parsed PDF chunks without calling the LLM"
    )
    inspect_parser.add_argument("--page", type=int, default=None, help="Filter by 1-based page number")
    inspect_parser.add_argument(
        "--non-boilerplate",
        action="store_true",
        help="Show only non-boilerplate technical chunks",
    )
    inspect_parser.set_defaults(func=_cmd_inspect_chunks)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
