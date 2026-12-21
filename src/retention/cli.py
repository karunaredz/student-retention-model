"""Command line interface: `srm <command>`.

Commands:
    prepare   download the data and build the warehouse (uses learning-analytics-pipeline)
    train     build features, compare models, evaluate, audit, save the model and reports
    serve     start the API at http://127.0.0.1:8000
    all       prepare, then train
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .config import Paths, default_paths


def cmd_prepare(paths: Paths, args: argparse.Namespace) -> int:
    from .data import prepare

    prepare(paths)
    return 0


def cmd_train(paths: Paths, args: argparse.Namespace) -> int:
    from .report import write_reports
    from .train import run

    if not paths.warehouse.exists():
        logging.error("No warehouse at %s. Run `srm prepare` first.", paths.warehouse)
        return 1
    result = run(paths, quick=args.quick)
    write_reports(result, paths.reports)
    ev = result.metadata["evaluation"]
    logging.info(
        "Chosen: %s | test AUC %.3f | recall at %.0f%% capacity %.3f",
        result.chosen,
        ev["auc"]["estimate"],
        100 * result.metadata["capacity"],
        ev["recall_at_capacity"]["estimate"],
    )
    return 0


def cmd_serve(paths: Paths, args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("retention.api:app", host=args.host, port=args.port)
    return 0


def cmd_all(paths: Paths, args: argparse.Namespace) -> int:
    return cmd_prepare(paths, args) or cmd_train(paths, args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="srm", description="Student early-warning model.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="download data and build the warehouse")
    for name in ("train", "all"):
        help_text = "train and evaluate" if name == "train" else "prepare, then train"
        p = sub.add_parser(name, help=help_text)
        p.add_argument(
            "--quick",
            action="store_true",
            help="skip nested cross-validation and the comparison of prediction days",
        )
    p = sub.add_parser("serve", help="start the API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    commands = {"prepare": cmd_prepare, "train": cmd_train, "serve": cmd_serve, "all": cmd_all}
    return commands[args.command](default_paths(), args)


if __name__ == "__main__":
    sys.exit(main())
