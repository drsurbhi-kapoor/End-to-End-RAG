"""End-to-end: ingest -> indexes -> answer with guardrails."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent


def run_step(script: str, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SRC / script)] + (extra or [])
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(SRC))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default="What is retrieval-augmented generation?")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="employee | hr_leadership | admin",
    )
    args = parser.parse_args()
    rebuild_flag = ["--rebuild"] if args.rebuild else []
    if not args.skip_index:
        run_step("01_ingest.py", rebuild_flag)
        run_step("02_index_dense.py", rebuild_flag)
        run_step("03_index_sparse.py", rebuild_flag)
    extra = [args.query]
    if args.role:
        extra = ["--role", args.role, args.query]
    run_step("08_guardrails.py", extra)


if __name__ == "__main__":
    main()