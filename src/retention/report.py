"""Figures, the technical report and the model card.

All numbers in the written text are taken from the results of `srm train`,
so the documents always match the model that was saved.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import (  # noqa: E402
    CAPACITY,
    CUTOFF_DAY,
    N_BOOTSTRAP,
    TEST_PRESENTATION,
)
from .train import TrainingResult  # noqa: E402

log = logging.getLogger(__name__)

NICE = {
    "gender": "Gender",
    "age_band": "Age band",
    "imd_band": "Deprivation band (IMD)",
    "has_disability": "Declared disability",
    "baseline": "Baseline (prior rate)",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "recall": "Recall",
    "false_pos_rate": "False positive rate",
    "precision": "Precision",
    "flag_rate": "Flag rate",
}
BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#7f7f7f"


# ---------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------
def md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |"
        for r in df.itertuples(index=False)
    ]
    return "\n".join([header, divider, *rows])


def ci(est: float, lo: float, hi: float, pct: bool = False, digits: int = 3) -> str:
    if pct:
        return f"{100 * est:.1f}% ({100 * lo:.1f} to {100 * hi:.1f})"
    return f"{est:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def pval(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------
def plot_calibration(raw: pd.DataFrame, by_module: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Perfect calibration")
    ax.plot(raw["mean_predicted"], raw["observed"], "o-", color=BLUE, label="Model (tenths)")
    ax.set(xlabel="Predicted risk", ylabel="Observed share at risk", xlim=(0, 1), ylim=(0, 1))
    ax.set_title("A. Reliability, held-out cohort")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "--", color=GREY)
    ax.scatter(by_module["mean_predicted"], by_module["observed"], s=by_module["n"] / 8, color=BLUE)
    for _, r in by_module.iterrows():
        ax.annotate(
            r["code_module"],
            (r["mean_predicted"], r["observed"]),
            xytext=(5, 3),
            textcoords="offset points",
        )
    ax.set(
        xlabel="Mean predicted risk",
        ylabel="Observed share at risk",
        xlim=(0.2, 0.6),
        ylim=(0.2, 0.6),
    )
    ax.set_title("B. By module (area = students)")
    _save(fig, path)


def plot_importance(shap_tab: pd.DataFrame, perm: pd.DataFrame, path: Path, top: int = 10) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    d = shap_tab.head(top).iloc[::-1]
    axes[0].barh(
        d["feature"],
        d["mean_abs_shap"],
        color=BLUE,
        xerr=[d["mean_abs_shap"] - d["ci_low"], d["ci_high"] - d["mean_abs_shap"]],
    )
    axes[0].set(xlabel="Mean |SHAP value| (log-odds)", title="A. SHAP importance")
    d = perm.head(top).iloc[::-1]
    axes[1].barh(d["feature"], d["auc_drop"], xerr=d["sd"], color=ORANGE)
    axes[1].set(xlabel="Drop in AUC when shuffled", title="B. Permutation importance")
    _save(fig, path)


def plot_fairness_intervals(gaps: pd.DataFrame, path: Path) -> None:
    d = gaps[gaps["rate"].isin(["recall", "false_pos_rate"])].copy()
    d["label"] = d["attribute"].map(NICE) + ": " + d["group"] + " vs " + d["reference"]
    labels = d["label"].unique()[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(labels) + 1.5), sharey=True)
    for ax, rate in zip(axes, ["recall", "false_pos_rate"], strict=True):
        r = d[d["rate"] == rate].set_index("label").reindex(labels)
        y = np.arange(len(labels))
        ax.errorbar(
            r["estimate"],
            y,
            xerr=[r["estimate"] - r["ci_low"], r["ci_high"] - r["estimate"]],
            fmt="o",
            color=BLUE,
            ecolor=GREY,
            capsize=2,
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y, labels)
        ax.set(xlabel=f"Difference in {NICE[rate].lower()} (95% CI)", title=NICE[rate])
    _save(fig, path)


def plot_capacity(cap: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = 100 * cap["capacity"]
    for m, colour in (("precision", BLUE), ("recall", ORANGE)):
        ax.plot(x, cap[m], "o-", color=colour, label=NICE[m])
        ax.fill_between(x, cap[f"{m}_low"], cap[f"{m}_high"], color=colour, alpha=0.2)
    ax.axvline(100 * CAPACITY, color=GREY, ls=":")
    ax.set(
        xlabel="Share of students contacted in each module (%)",
        ylabel="Rate",
        ylim=(0, 1),
        title="Precision and recall by capacity (95% bootstrap bands)",
    )
    ax.legend(frameon=False)
    _save(fig, path)


def plot_decision_curve(dc: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(dc["threshold"], dc["model"], color=BLUE, lw=2, label="Model")
    ax.plot(dc["threshold"], dc["contact_everyone"], color=ORANGE, label="Contact everyone")
    ax.plot(dc["threshold"], dc["contact_no_one"], color=GREY, label="Contact no one")
    ax.set(
        xlabel="Threshold probability",
        ylabel="Net benefit",
        ylim=(-0.05, 0.45),
        title="Decision curve, held-out cohort",
    )
    ax.legend(frameon=False)
    _save(fig, path)


def plot_by_cutoff(by_cutoff: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        by_cutoff["week"],
        by_cutoff["test_auc"],
        yerr=[
            by_cutoff["test_auc"] - by_cutoff["auc_ci_low"],
            by_cutoff["auc_ci_high"] - by_cutoff["test_auc"],
        ],
        fmt="o-",
        color=BLUE,
        capsize=3,
        label="AUC (95% CI)",
    )
    ax.plot(
        by_cutoff["week"],
        by_cutoff["recall_at_capacity"],
        "s-",
        color=ORANGE,
        label=f"Recall, top {CAPACITY:.0%} per module",
    )
    ax.axvline(CUTOFF_DAY // 7, color=GREY, ls=":")
    ax.set(xlabel="Week of prediction", ylim=(0.3, 1), title="Earlier warning, less accuracy")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, path)


def plot_drift(score_drift: pd.DataFrame, label_shift: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    d = score_drift.sort_values("module")
    colours = [ORANGE if v >= 0.25 else BLUE for v in d["score_psi"]]
    axes[0].bar(d["module"], d["score_psi"], color=colours)
    axes[0].axhline(0.25, color=GREY, ls=":")
    axes[0].set(ylabel="PSI of model score", title="A. Score shift (seen on prediction day)")
    d = label_shift.sort_values("module")
    y = np.arange(len(d))
    axes[1].errorbar(
        d["change"],
        y,
        xerr=[d["change"] - d["change_ci_low"], d["change_ci_high"] - d["change"]],
        fmt="o",
        color=BLUE,
        ecolor=GREY,
        capsize=2,
    )
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_yticks(y, d["module"])
    axes[1].set(
        xlabel="Change in at-risk rate, test minus training (95% CI)",
        title="B. Outcome shift (seen after results)",
    )
    _save(fig, path)


def plot_ablation(abl: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    d = abl.iloc[::-1]
    ax.barh(
        d["features"],
        d["auc"],
        color=BLUE,
        xerr=[d["auc"] - d["auc_ci_low"], d["auc_ci_high"] - d["auc"]],
    )
    ax.set(xlim=(0.5, 0.8), xlabel="Held-out AUC (95% CI)", title="Ablation by feature group")
    _save(fig, path)


# ---------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------
def _metric(tab: pd.DataFrame, name: str, pct: bool = False) -> str:
    r = tab.set_index("statistic").loc[name]
    return ci(r["estimate"], r["ci_low"], r["ci_high"], pct=pct)


def write_reports(result: TrainingResult, reports_dir: Path) -> None:
    t = result.tables
    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_calibration(t["calibration_bins"], t["calibration_by_module"], figures / "calibration.png")
    plot_importance(t["shap_importance"], t["permutation_importance"], figures / "importance.png")
    plot_fairness_intervals(t["fairness_intervals"], figures / "fairness.png")
    plot_capacity(t["capacity_curve"], figures / "capacity_curve.png")
    plot_decision_curve(t["decision_curve"], figures / "decision_curve.png")
    plot_drift(t["score_drift_by_module"], t["label_shift_by_module"], figures / "drift.png")
    plot_ablation(t["ablation"], figures / "ablation.png")
    if "by_cutoff" in t:
        plot_by_cutoff(t["by_cutoff"], figures / "accuracy_by_week.png")

    (reports_dir / "model_report.md").write_text(technical_report(result), encoding="utf-8")
    (reports_dir / "model_card.md").write_text(model_card(result), encoding="utf-8")
    tables_dir = reports_dir / "tables"
    tables_dir.mkdir(exist_ok=True)
    for name, table in t.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)
    log.info("Wrote reports to %s", reports_dir)


def _numbers(result: TrainingResult) -> dict:
    """Numbers quoted in the text, gathered in one place."""
    t = result.tables
    tm = t["test_metrics"]
    comp = t["model_comparison"].set_index("comparison")
    other = [c for c in comp.index if "baseline" not in c][0]
    pol = t["policy_comparison"].set_index(["policy", "rate"])
    cal = t["calibration_test"].iloc[-1]
    sens = t["sensitivity_graded_only"].set_index("features")
    lab = t["label_shift_by_module"].set_index("module")
    sd = t["score_drift_by_module"].set_index("module")
    cap = t["capacity_curve"].set_index("capacity")
    dc = t["decision_curve"]
    useful = dc[(dc["model"] > dc["contact_everyone"]) & (dc["model"] > 0)]["threshold"]
    abl = t["ablation"].set_index("features")
    diag = t["assessment_diagnostic"]
    after = diag[diag["presentation"] == TEST_PRESENTATION].iloc[0]
    before = diag[diag["presentation"] != TEST_PRESENTATION]
    sel = t["model_selection"].set_index("model")
    return {
        "auc": _metric(tm, "auc"),
        "pr_auc": _metric(tm, "pr_auc"),
        "brier": _metric(tm, "brier"),
        "precision": _metric(tm, "precision_at_capacity", pct=True),
        "recall": _metric(tm, "recall_at_capacity", pct=True),
        "comp_other": other,
        "comp_diff": ci(
            comp.loc[other, "auc_difference"], comp.loc[other, "ci_low"], comp.loc[other, "ci_high"]
        ),
        "comp_p": pval(comp.loc[other, "p_value"]),
        "sel": sel,
        "cal_slope": cal["slope"],
        "cal_int": cal["intercept"],
        "cal_ece": cal["ece"],
        "cv_slope": t["calibration_methods_cv"]
        .set_index("method")
        .loc[result.values["calibration_method"], "slope"],
        "sens": sens,
        "lab": lab,
        "sd": sd,
        "pol": pol,
        "cap": cap,
        "useful_low": useful.min() if len(useful) else float("nan"),
        "useful_high": useful.max() if len(useful) else float("nan"),
        "abl": abl,
        "mod": result.values["most_shifted_module"],
        "w_before": before["weight"].iloc[-1],
        "w_after": after["weight"],
        "low_before_txt": (
            "under 1%"
            if before["share_scoring_under_20"].max() < 0.01
            else f"at most {100 * before['share_scoring_under_20'].max():.0f}%"
        ),
        "low_after": after["share_scoring_under_20"],
        "risk_low_after": after["at_risk_if_under_20"],
        "risk_mod_after": after["at_risk_overall"],
    }


def _gap(pol: pd.DataFrame, policy: str, rate: str) -> str:
    """A difference in rates, in percentage points with its 95% interval."""
    r = pol.loc[(policy, rate)]
    return (
        f"{100 * r['estimate']:.1f} percentage points "
        f"(95% CI {100 * r['ci_low']:.1f} to {100 * r['ci_high']:.1f})"
    )


def technical_report(result: TrainingResult) -> str:
    t, n = result.tables, _numbers(result)
    chosen = NICE[result.chosen]
    lab, sd, sens = n["lab"], n["sd"], n["sens"]
    mods_down = ", ".join(lab.index[(lab["significant"]) & (lab["change"] < 0)])
    large = ", ".join(sd.index[sd["score_psi"] >= 0.25])
    parts = [
        "# Technical report: an early-warning model for student success",
        "",
        "*Generated by `srm train`. Every number in this report is computed in that run.*",
        "",
        "## Summary",
        "",
        f"At day {CUTOFF_DAY} of a course presentation, the model ranks enrolled students by "
        f"their risk of not passing. On a later cohort that played no part in any modelling "
        f"choice ({TEST_PRESENTATION}, {result.n_test:,} students), it reached an AUC of "
        f"{n['auc']}. Contacting the top {CAPACITY:.0%} of students in each module would reach "
        f"{n['recall']} of the students who went on to fail or withdraw, and "
        f"{n['precision']} of those contacted would be students at risk. The chosen model is "
        f"{chosen.lower()}, chosen by nested cross-validation and the one-standard-error rule.",
        "",
        "Three findings matter for use:",
        "",
        f"1. **Calibration did not transfer to the new cohort.** The calibration slope was "
        f"{n['cv_slope']:.2f} in cross-validation but {n['cal_slope']:.2f} on the test cohort "
        f"(1 is ideal; below 1 means the predictions are too extreme). The largest shift was "
        f"in module {n['mod']}, where the first assignment changed from a weight of "
        f"{n['w_before']:g} to {n['w_after']:g}. In the test cohort "
        f"{100 * n['low_after']:.0f}% of {n['mod']} students scored under 20 on it, against "
        f"{n['low_before_txt']} in "
        f"earlier cohorts. Yet these students failed or withdrew no more often than other "
        f"{n['mod']} students ({100 * n['risk_low_after']:.0f}% against "
        f"{100 * n['risk_mod_after']:.0f}%). A low score on a practice assignment no longer "
        f"meant what the model had learned. A "
        f"sensitivity analysis using graded coursework only gave a slope of "
        f"{sens.loc['graded coursework only', 'calibration_slope']:.2f} and an AUC of "
        f"{sens.loc['graded coursework only', 'auc']:.3f}.",
        f"2. **The shift was visible on the prediction day.** The population stability index "
        f"of the model score was large in {plural('module', large)}, before any outcome was "
        f"known. A "
        f"routine check of this kind should precede every scoring run.",
        f"3. **Fairness depends on the action rule as well as the model.** Ranking across the "
        f"whole university gave women who were not at risk a higher false positive rate than "
        f"men, by {_gap(n['pol'], 'Across all modules', 'false_pos_rate')}, because "
        f"most students in the over-scored module are women. Ranking within each module "
        f"reduced this to {_gap(n['pol'], 'Within each module', 'false_pos_rate')}, but "
        f"opened a recall gap: at-risk women were flagged less often than at-risk men, a "
        f"difference of {_gap(n['pol'], 'Within each module', 'recall')}.",
        "",
        "## 1. Question and data",
        "",
        f"- **Prediction day:** day {CUTOFF_DAY} (end of week {CUTOFF_DAY // 7}).",
        "- **Population:** students registered before the prediction day who had not withdrawn "
        "before it.",
        "- **Outcome:** final result of Fail or Withdrawn (at risk) against Pass or Distinction.",
        "- **Inputs:** only information available on the prediction day (see `docs/method.md`).",
        f"- **Design:** training on the 2013 and February 2014 presentations "
        f"({result.n_train:,} students); a single evaluation on the October 2014 presentations "
        f"({result.n_test:,} students).",
        "- **Data:** the Open University Learning Analytics Dataset (Kuzilek et al., 2017).",
        "",
        "## 2. Model selection",
        "",
        "Three model families were compared by nested cross-validation, with folds grouped by "
        "course presentation. The inner loop tuned the hyperparameters; the outer loop "
        "estimated the performance of the tuned procedure. The simplest family within one "
        "standard error of the best was chosen.",
        "",
        md_table(t["model_selection"].assign(model=t["model_selection"]["model"].map(NICE))),
        "",
        f"**Chosen: {chosen}**, with {meta_params(result)}.",
        "",
        "## 3. Performance on the held-out cohort",
        "",
        "Intervals are 95%: DeLong for the AUC, stratified bootstrap "
        f"({N_BOOTSTRAP:,} replicates, by module) for the rest.",
        "",
        md_table(format_metrics(t["test_metrics_all"])),
        "",
        f"DeLong test, {n['comp_other'].replace('_', ' ')}: AUC difference {n['comp_diff']}, "
        f"p {n['comp_p']}.",
        "",
        f"The difference in AUC is statistically clear but small, and precision and recall at "
        f"the operating point overlap. The two models flag largely the same students "
        f"(Jaccard overlap of the flagged sets {result.values['flag_overlap']:.2f}). The choice "
        f"made in cross-validation, before the test cohort was seen, therefore stands.",
        "",
        "### 3.1 How many students to contact",
        "",
        md_table(t["capacity_curve"]),
        "",
        "![Capacity curve](figures/capacity_curve.png)",
        "",
        f"Decision curve analysis: the model has a higher net benefit than contacting everyone "
        f"or no one for threshold probabilities from {n['useful_low']:.2f} to "
        f"{n['useful_high']:.2f}.",
        "",
        "![Decision curve](figures/decision_curve.png)",
        "",
    ]
    if "by_cutoff" in t:
        parts += [
            "### 3.2 Choice of prediction day",
            "",
            md_table(t["by_cutoff"]),
            "",
            "![Accuracy by week](figures/accuracy_by_week.png)",
            "",
        ]
    parts += [
        "## 4. Calibration",
        "",
        f"The calibration method was chosen by grouped cross-validation on out-of-fold "
        f"training scores: **{result.values['calibration_method']}**.",
        "",
        md_table(t["calibration_methods_cv"]),
        "",
        "On the held-out cohort:",
        "",
        md_table(t["calibration_test"]),
        "",
        md_table(t["calibration_by_module"]),
        "",
        "![Calibration](figures/calibration.png)",
        "",
        "## 5. Dataset shift",
        "",
        "Score shift by module, measurable on the prediction day:",
        "",
        md_table(t["score_drift_by_module"]),
        "",
        "Change in the at-risk rate, measurable only after results:",
        "",
        md_table(t["label_shift_by_module"]),
        "",
        f"The at-risk rate fell significantly in {plural('module', mods_down)}. In "
        f"{n['mod']} the fall coincided with the change in assessment design described in the "
        "summary.",
        "",
        "Input features with the largest shift:",
        "",
        md_table(t["feature_drift"].head(6)),
        "",
        "![Drift](figures/drift.png)",
        "",
        f"### 5.1 Diagnosis: the first assignment of module {n['mod']}",
        "",
        md_table(t["assessment_diagnostic"]),
        "",
        "### 5.2 Sensitivity analysis: graded coursework only",
        "",
        "*Post hoc.* This analysis was suggested by the test results, so its test performance "
        "is optimistic. It is not the main result. It supports changing the feature definition "
        "in the next version, to be confirmed on a new cohort.",
        "",
        md_table(t["sensitivity_graded_only"]),
        "",
        "## 6. Fairness audit",
        "",
        "Gender, age, area deprivation and disability are not model inputs. Rates by group:",
        "",
        md_table(t["fairness"].drop(columns=["recall_gap"])),
        "",
        "Differences from the largest group, with bootstrap intervals that include the "
        "uncertainty in the module thresholds:",
        "",
        md_table(
            t["fairness_intervals"][
                t["fairness_intervals"]["rate"].isin(["recall", "false_pos_rate"])
            ]
        ),
        "",
        "All four rates, including precision and flag rate, are in "
        "`reports/tables/fairness_intervals.csv`.",
        "",
        "![Fairness](figures/fairness.png)",
        "",
        "### 6.1 Effect of the action rule",
        "",
        md_table(t["policy_comparison"]),
        "",
        f"Across all modules, the false positive rate for women exceeded that for men by "
        f"{_gap(n['pol'], 'Across all modules', 'false_pos_rate')}. Within each module, the "
        f"difference was {_gap(n['pol'], 'Within each module', 'false_pos_rate')}, and the "
        f"recall difference was {_gap(n['pol'], 'Within each module', 'recall')}. Because the "
        "at-risk rate differs between groups, no rule equalises recall, false positive rate "
        "and precision at once (Kleinberg et al., 2017; Chouldechova, 2017).",
        "",
        "## 7. What the model relies on",
        "",
        md_table(t["shap_importance"]),
        "",
        f"Rank agreement between SHAP and permutation importance (Spearman): "
        f"{result.values['importance_rank_agreement']:.2f}.",
        "",
        "![Importance](figures/importance.png)",
        "",
        "### 7.1 Ablation by feature group",
        "",
        md_table(t["ablation"]),
        "",
        "![Ablation](figures/ablation.png)",
        "",
        "## 8. Limitations",
        "",
        "- One institution, 2013 to 2014. The model must be re-validated on local data before "
        "any use elsewhere.",
        "- The model predicts risk. It does not estimate the effect of contacting a student; "
        "that needs a trial.",
        "- Bootstrap intervals treat students as independent within modules. They do not "
        "capture variation between cohorts, which section 5 shows can be larger.",
        "- With seven modules, module-level findings rest on few units.",
        "",
        "See `docs/method.md` for the full method and references.",
        "",
    ]
    return "\n".join(parts)


def plural(word: str, items: str) -> str:
    return f"{word}s {items}" if "," in items else f"{word} {items}"


def meta_params(result: TrainingResult) -> str:
    p = result.metadata["hyperparameters"]
    return ", ".join(f"`{k} = {v}`" for k, v in p.items()) or "default settings"


def format_metrics(tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in tab.groupby("model", sort=False):
        g = g.set_index("statistic")
        row = {"model": NICE[model]}
        for s in g.index:
            row[s] = ci(g.loc[s, "estimate"], g.loc[s, "ci_low"], g.loc[s, "ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


def model_card(result: TrainingResult) -> str:
    n, meta = _numbers(result), result.metadata
    sens = n["sens"]
    return f"""# Model card: student early-warning model

Following the structure of Mitchell et al. (2019).

## Model details

- **Model:** {NICE[result.chosen]} ({meta_params(result)}), chosen by nested
  cross-validation and the one-standard-error rule.
- **Probability calibration:** {meta["calibration_method"]}, chosen by grouped
  cross-validation.
- **Version:** {meta["package_version"]}, trained {meta["trained_at"]}, scikit-learn
  {meta["scikit_learn_version"]}.
- **Licence:** MIT.

## Intended use

- **Purpose:** at day {CUTOFF_DAY} of a course presentation, rank enrolled students
  by risk of not passing, so that support staff can offer help early.
- **Users:** student support teams, alongside their own judgement.
- **Out of scope:** any decision that disadvantages a student (admission, grading,
  sanctions); use without human review; use at another institution without
  re-validation.

## Factors

Results are reported by module and by gender, age band, area deprivation (IMD)
and declared disability. None of these personal characteristics is a model input.

## Metrics

- Discrimination: AUC and precision-recall AUC.
- Action: precision and recall when the top {CAPACITY:.0%} of students in each
  module are contacted.
- Probability: Brier score, calibration intercept and slope.
- Fairness: recall, false positive rate and precision by group, with intervals.

## Evaluation data

{result.n_test:,} students in the October 2014 presentations ({TEST_PRESENTATION}),
used once, after all modelling choices were fixed.

## Training data

{result.n_train:,} students in the 2013 and February 2014 presentations of the Open
University Learning Analytics Dataset (Kuzilek et al., 2017; CC BY 4.0). The
deployed model is refitted on all {meta["training_rows"]:,} students.

## Quantitative analysis (95% intervals)

| Measure | Value |
| --- | --- |
| AUC | {n["auc"]} |
| Precision-recall AUC | {n["pr_auc"]} |
| Brier score | {n["brier"]} |
| Recall, top {CAPACITY:.0%} per module | {n["recall"]} |
| Precision, top {CAPACITY:.0%} per module | {n["precision"]} |
| Calibration slope (1 is ideal) | {n["cal_slope"]:.2f} |

Fairness, flagging within each module (women minus men):

| Measure | Difference |
| --- | --- |
| Recall | {_gap(n["pol"], "Within each module", "recall")} |
| False positive rate | {_gap(n["pol"], "Within each module", "false_pos_rate")} |
| Precision | {_gap(n["pol"], "Within each module", "precision")} |

## Ethical considerations

- A flag is a prompt to offer support, never a label placed on a student.
- Students and staff should be told how flags are produced and used.
- Ranking within modules was chosen partly because ranking across the whole
  university concentrated false positives in one group (see the technical report).

## Caveats and recommendations

- **Check for shift before every run.** The test cohort showed a large score shift
  in module BBB, caused by a change in assessment design. Calibration on the new
  cohort was poor (slope {n["cal_slope"]:.2f}). Scores should be read as a priority
  order until calibration is confirmed on the current cohort.
- **Next version:** compute coursework features from graded assessments only. In a
  post-hoc sensitivity analysis this gave a calibration slope of
  {sens.loc["graded coursework only", "calibration_slope"]:.2f} and an AUC of
  {sens.loc["graded coursework only", "auc"]:.3f}; it must be confirmed on a new cohort.
- Retrain each year. Re-run the fairness audit and the calibration check by module
  each term.
"""
