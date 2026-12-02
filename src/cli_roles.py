"""Shared --role flag for CLI entrypoints."""

from __future__ import annotations

import argparse

from retrieval_policy import resolve_user_role


def add_role_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="Caller role: employee | hr_leadership | admin (default: env USER_ROLE or employee)",
    )


def role_from_args(args: argparse.Namespace) -> str:
    return resolve_user_role(getattr(args, "role", None))
