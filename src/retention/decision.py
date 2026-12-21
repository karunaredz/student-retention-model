"""Is the model worth using, and at what level of effort?

Two views help a manager choose how many students to contact:

* **Capacity curve.** For each share of students contacted (5% to 50%), the
  precision (share of contacted students who were at risk) and recall
  (share of at-risk students who were contacted), with bootstrap intervals.
* **Decision curve analysis** (Vickers and Elkin, 2006). For a threshold
  probability pt, the net benefit is

      NB(pt) = TP/n - FP/n * pt / (1 - pt).

  pt expresses how many unneeded contacts one is willing to make to reach one
  student who needs help: at pt = 0.2, four unneeded contacts are accepted
  per student helped. A model is useful at pt if its net benefit is above
  both "contact everyone" and "contact no one" (net benefit 0). Net benefit
  needs calibrated probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CAPACITY_GRID
from .model import flag_students
from .stats import bootstrap


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    n, prevalence = len(y), y.mean()
    rows = []
    for pt in thresholds:
        flag = p >= pt
        tp = (flag & (y == 1)).sum() / n
        fp = (flag & (y == 0)).sum() / n
        w = pt / (1 - pt)
        rows.append(
            {
                "threshold": pt,
                "model": tp - fp * w,
                "contact_everyone": prevalence - (1 - prevalence) * w,
                "contact_no_one": 0.0,
            }
        )
    return pd.DataFrame(rows).round(4)


def capacity_curve(
    y: np.ndarray, scores: np.ndarray, modules: np.ndarray, n_boot: int = 500
) -> pd.DataFrame:
    """Precision and recall at each capacity, flagging within each module."""
    y, scores, modules = np.asarray(y), np.asarray(scores), np.asarray(modules)
    rows = []
    for capacity in CAPACITY_GRID:

        def stat(idx: np.ndarray, capacity: float = capacity) -> dict[str, float]:
            flags = flag_students(scores[idx], capacity, groups=modules[idx])
            yy = y[idx]
            tp = (flags & (yy == 1)).sum()
            return {"precision": tp / max(flags.sum(), 1), "recall": tp / max(yy.sum(), 1)}

        boot = bootstrap(stat, len(y), strata=modules, n_boot=n_boot).set_index("statistic")
        rows.append(
            {
                "capacity": capacity,
                **{
                    f"{m}{suffix}": boot.loc[m, col]
                    for m in ("precision", "recall")
                    for suffix, col in (("", "estimate"), ("_low", "ci_low"), ("_high", "ci_high"))
                },
            }
        )
    return pd.DataFrame(rows).round(3)
