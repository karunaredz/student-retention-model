# student-retention-model

An early-warning model for student success, built on real university data.

**Four weeks into a course, which students are at risk of not passing?**
The model scores every enrolled student so that support teams can contact
the right people early, while there is still time to help.

The project covers the whole path from data to a working service:
leakage-safe features in SQL, honest evaluation on a later cohort, a
capacity-based action rule, calibration checks, a fairness audit, a model
card, a FastAPI service, a Docker image, tests and CI.

It builds on the companion repository
[learning-analytics-pipeline](https://github.com/karunaredz/learning-analytics-pipeline),
which downloads the data, checks it and builds the warehouse tables.

## Results

Trained on the 2013 and February 2014 presentations, tested on the
**9,214 students of the October 2014 presentations**, which the model never saw.

| Measure | Value |
| --- | --- |
| AUC (held-out cohort) | 0.732 |
| Share of flagged students who were at risk | 72.5% |
| Share of at-risk students found, flagging 20% | 35.6% |
| At-risk rate in the test cohort | 40.8% |

Flagging 20% of students at random would find 20% of those at risk; the model
finds 35.6%. Predicting later finds more (AUC 0.79 at week 8, 0.85 at week 16),
but leaves less time to act. The full results are in
[reports/model_report.md](reports/model_report.md) and the
[model card](reports/model_card.md).

![Accuracy by week](reports/figures/accuracy_by_week.png)

### What the fairness audit found

Gender is not a model input, yet the first version flagged women who were
not at risk far more often than men (18.9% against 5.2%). The cause was a
change in one module: module BBB had a much lower at-risk rate in October
2014 than before, the model over-predicted risk there, and most BBB students
are women. Within each module, the gap was much smaller.

The fix was to change the action rule, not the model: flag the top 20%
**within each module**, so one module cannot crowd out the rest. This also
matches how support teams work. Precision rose from 67.0% to 72.5%, recall
from 32.8% to 35.6%, and the false positive rates became 10.8% (women) and
8.1% (men). Recall is now higher for men (38.4%) than for women (31.5%), a
trade-off the model card reports and that should be watched.

![Fairness audit](reports/figures/fairness.png)

## How it works

```mermaid
flowchart LR
    A[learning-analytics-pipeline<br/>DuckDB warehouse] --> B[features.py<br/>SQL at day 28]
    B --> C[train.py<br/>compare, test on 2014J]
    C --> D[report.py<br/>report and model card]
    C --> E[models/<br/>model.joblib + metadata]
    E --> F[api.py<br/>FastAPI service]
    F --> G[Docker image]
```

1. **Features known on the prediction day.** `features.py` builds one row per
   student with SQL. Activity, submissions and scores are counted only before
   day 28, and only coursework due before day 28 counts as missed. Students
   who registered later or had already withdrawn are left out. Tests check
   that adding activity after the cutoff changes nothing.
2. **Honest evaluation.** Models are compared with cross-validation grouped by
   course presentation, then tested once on a later cohort. This is how the
   model would be used: built on past cohorts, applied to a new one.
3. **Turning scores into action.** Support teams can only contact so many
   students, so the model flags the top 20% by risk in each module, and is
   judged on precision and recall at that level, not on accuracy alone.
4. **Checks before use.** Calibration (overall and by module), permutation
   feature importance, a fairness audit by gender, age, area deprivation and
   disability, and accuracy by prediction week.
5. **A service.** The final model is refitted on all cohorts and served by a
   FastAPI app with input validation, single and batch scoring.

Gender, age, deprivation and disability are **not** model inputs. They are
used only to audit the model. More detail on each choice is in
[docs/method.md](docs/method.md).

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/karunaredz/student-retention-model.git
cd student-retention-model
uv sync

uv run srm prepare   # download, check and build the warehouse
uv run srm train     # train, evaluate, audit, write reports/ and models/
uv run srm serve     # API at http://127.0.0.1:8000/docs
```

`srm train --quick` skips the comparison of prediction weeks.

### Score a student

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"highest_education": "A Level or Equivalent", "code_module": "BBB",
       "num_of_prev_attempts": 0, "studied_credits": 60, "registration_day": -40,
       "clicks_before_start": 25, "clicks_to_date": 60, "active_days_to_date": 6,
       "resources_to_date": 12, "days_since_last_active": 9, "clicks_last_2_weeks": 8,
       "n_due_to_date": 1, "n_submitted_to_date": 0, "n_missing_to_date": 1,
       "mean_score_to_date": null, "n_late_to_date": 0}'
```

The answer gives the estimated risk, the module's threshold and whether the
student is flagged. `/predict/batch` takes a list of students.

### With Docker

```bash
docker build -t student-retention-model .
docker run --rm -p 8000:8000 student-retention-model
```

### Tests

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests use a tiny hand-made warehouse and synthetic features, so they run
in seconds without the real data. CI runs them on every push, then builds the
Docker image and checks that the API answers.

## Project layout

```
src/retention/
    config.py      prediction day, features, split, capacity
    data.py        prepare the warehouse (uses learning-analytics-pipeline)
    features.py    leakage-safe features in SQL
    model.py       models, time split, cross-validation, flagging, evaluation
    fairness.py    group metrics for the fairness audit
    train.py       the full training run
    report.py      figures, model report and model card
    api.py         FastAPI service
    cli.py         the `srm` command
tests/             features, model, fairness and API tests
reports/           model report, model card and figures
models/            trained model and metadata
docs/method.md     the reasoning behind each choice
```

## Data

Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017). Open University Learning
Analytics dataset. *Scientific Data*, 4, 170171.
https://doi.org/10.1038/sdata.2017.171

The dataset is released under a
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence. It is
downloaded when you run `srm prepare` and is not stored in this repository.

## Licence

Code: MIT. See [LICENSE](LICENSE).
