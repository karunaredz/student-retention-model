# Model card: student early-warning model

## Purpose

Identify, at day 28 of a course presentation (end of week 4),
students currently enrolled who are at risk of **not passing** (they will fail
or withdraw), so that student support teams can contact them early.

**Intended use:** to help decide whom to offer support to, alongside staff
judgement. **Not intended** for any decision that disadvantages a student
(for example admission, grading or sanctions), and not for use without
human review.

## Data

The Open University Learning Analytics Dataset (Kuzilek et al., 2017, CC BY
4.0): real, anonymised data for 22 presentations of 7 modules in 2013 and 2014,
prepared by the companion `learning-analytics-pipeline` repository.

- Population: students registered before day 28 who had not withdrawn
  before it (27,535 students).
- Target: final result is Fail or Withdrawn (41% of the
  test presentation).
- Inputs: online activity before the prediction day, coursework due and
  submitted before it, prior attempts, study load, registration timing,
  highest previous education and module.
- **Not used as inputs:** gender, age, area deprivation (IMD), disability and
  region. These are used only for the fairness audit.

## Evaluation

Trained on presentations from 2013 and February 2014, tested on the
9,214 students of the October 2014 presentations (2014J),
which the model never saw.

| Measure | Value |
| --- | --- |
| AUC | 0.732 |
| Precision-recall AUC | 0.638 |
| Brier score | 0.214 |
| At-risk students found, top 20% per module | 35.6% |
| Share of flagged students who were at risk | 72.5% |

Predicting later in the course is more accurate; see
`reports/model_report.md` for accuracy by week.

## Fairness

Personal characteristics are not model inputs, but the audit checks every group.

**Finding.** Flagging the top 20% of students across all modules
flagged women who were not at risk far more often than men
(18.9% against 5.2%).
The cause was not gender: within each module, false positive rates for
women and men were much closer. One module (BBB) had a much lower at-risk rate
in the test presentation than in earlier runs, so the model over-predicted
risk there, and most of that module's students are women.

**Fix.** The model flags the top 20% **within each module**. This
matches how support is organised (each module team gets its own list) and
stops a change in one module from crowding out the others. Overall precision
rose from 67.0% to 72.5% and recall from
32.8% to 35.6%. The false positive rates are
now 10.8% (women) and 8.1% (men).
Recall moved the other way: 31.5% for women against
38.4% for men (before: 33.5% and
32.4%). No single rule closes every gap at once, so this
trade-off is reported rather than hidden.

**Other differences** (see `reports/model_report.md`), for example by area
deprivation, partly follow real differences in risk between groups. They
should be monitored each term, and support offered in ways that do not
stigmatise any group.

## Limitations

- The data are from one UK distance-learning university in 2013 and 2014. A
  model for another institution must be retrained and re-checked on its own data.
- Online activity measures engagement with one system only; students may be
  studying in other ways.
- The model predicts risk; it does not explain causes. Low activity can have
  many reasons.
- Students with missing data (e.g. no activity yet) are scored, with the
  missing values flagged to the model.
- Risk is over-estimated at the very top: students given a risk above about
  0.85 went on to not pass about 65% of the time. The ranking is still useful,
  but the scores should be read as a priority order, not exact chances.
- A module whose results change from one year to the next (BBB in 2014) can
  be mis-scored until the model is retrained. Check calibration by module
  each term.

## Maintenance

Retrain each year on new cohorts, re-run the fairness audit, and compare
predicted risk with actual outcomes each term.
