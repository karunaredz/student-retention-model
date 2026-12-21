# Model card: student early-warning model

Following the structure of Mitchell et al. (2019).

## Model details

- **Model:** Logistic regression (`alpha = 10.0`), chosen by nested
  cross-validation and the one-standard-error rule.
- **Probability calibration:** none, chosen by grouped
  cross-validation.
- **Version:** 0.2.0, trained 2026-12-21 23:24 UTC, scikit-learn
  1.10.0.
- **Licence:** MIT.

## Intended use

- **Purpose:** at day 28 of a course presentation, rank enrolled students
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
- Action: precision and recall when the top 20% of students in each
  module are contacted.
- Probability: Brier score, calibration intercept and slope.
- Fairness: recall, false positive rate and precision by group, with intervals.

## Evaluation data

9,214 students in the October 2014 presentations (2014J),
used once, after all modelling choices were fixed.

## Training data

18,321 students in the 2013 and February 2014 presentations of the Open
University Learning Analytics Dataset (Kuzilek et al., 2017; CC BY 4.0). The
deployed model is refitted on all 27,535 students.

## Quantitative analysis (95% intervals)

| Measure | Value |
| --- | --- |
| AUC | 0.725 (0.715 to 0.736) |
| Precision-recall AUC | 0.623 (0.606 to 0.639) |
| Brier score | 0.215 (0.210 to 0.220) |
| Recall, top 20% per module | 36.2% (35.2 to 37.2) |
| Precision, top 20% per module | 73.7% (71.5 to 75.6) |
| Calibration slope (1 is ideal) | 0.55 |

Fairness, flagging within each module (women minus men):

| Measure | Difference |
| --- | --- |
| Recall | -6.0 percentage points (95% CI -9.2 to -3.6) |
| False positive rate | 3.6 percentage points (95% CI 2.2 to 5.0) |
| Precision | -14.5 percentage points (95% CI -18.9 to -10.5) |

## Ethical considerations

- A flag is a prompt to offer support, never a label placed on a student.
- Students and staff should be told how flags are produced and used.
- Ranking within modules was chosen partly because ranking across the whole
  university concentrated false positives in one group (see the technical report).

## Caveats and recommendations

- **Check for shift before every run.** The test cohort showed a large score shift
  in module BBB, caused by a change in assessment design. Calibration on the new
  cohort was poor (slope 0.55). Scores should be read as a priority
  order until calibration is confirmed on the current cohort.
- **Next version:** compute coursework features from graded assessments only. In a
  post-hoc sensitivity analysis this gave a calibration slope of
  1.00 and an AUC of
  0.758; it must be confirmed on a new cohort.
- Retrain each year. Re-run the fairness audit and the calibration check by module
  each term.
