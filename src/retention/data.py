"""Get the data ready, using the companion learning-analytics-pipeline package.

`prepare` downloads and verifies the dataset, loads it into DuckDB and builds
the SQL models, all in this repository's `data` folder.
"""

from __future__ import annotations

import logging

import duckdb
from learning_analytics.config import Paths as PipelinePaths
from learning_analytics.download import download
from learning_analytics.load import load_raw
from learning_analytics.quality import RULES, run_rules
from learning_analytics.transform import build_models

from .config import Paths

log = logging.getLogger(__name__)


def prepare(paths: Paths) -> None:
    """Download, load, check and build the warehouse tables."""
    pipeline_paths = PipelinePaths(root=paths.root)
    download(pipeline_paths)
    paths.warehouse.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(paths.warehouse)) as con:
        load_raw(con, pipeline_paths.raw_dir)
        build_models(con)
        results = run_rules(con, RULES)
    errors = results[(results["severity"] == "error") & ~results["passed"]]
    if not errors.empty:
        raise RuntimeError(f"Data quality errors found:\n{errors}")
    log.info("Warehouse ready at %s", paths.warehouse)
