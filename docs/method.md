# Method notes

Why the model is built the way it is.

## 1. The question

At the end of week 4 (day 28) of a course presentation, which students who
are still enrolled will not pass (fail or withdraw)?

Week 4 is a balance. Earlier, there is little data and the model is weaker.
Later, it is more accurate, but some students have already left and there is
less time to help. The report shows this trade-off for weeks 2 to 16.

## 2. Who is scored

Only students who are enrolled on day 28: registered before it and not
withdrawn before it. A student who left in week 2 is not someone a support
team can contact in week 4, and including them would make the model look
better than it is.

## 3. Avoiding leakage

A feature may only use what is known on day 28.

| Feature group | Rule |
| --- | --- |
| Online activity | clicks and active days before day 28 |
| Recent activity | clicks in the 14 days before day 28, days since last active |
| Coursework | assessments due before day 28, submissions made before day 28 |
| Background | prior attempts, study load, registration day, previous education |
| Module | the module code |

The final result is used only as the target. The tests build a small
warehouse, add activity and submissions after day 28, and check that no
feature changes.

## 4. Evaluation

- **Time-based test set.** Train on the 2013 and February 2014 presentations,
  test on October 2014. A random split would mix students from the same course
  run into training and testing, and would overstate accuracy.
- **Grouped cross-validation.** Models are compared with five folds grouped
  by course presentation, using only the training cohorts.
- **Baseline.** A model that gives everyone the average risk (AUC 0.5) shows
  what "no skill" looks like.
- **Metrics.** AUC (ranking), precision-recall AUC, Brier score (probability
  accuracy), and precision and recall at the capacity the support team has.

Gradient boosting and logistic regression were close (cross-validated AUC
0.776 and 0.773). Gradient boosting was chosen on cross-validation, before
looking at the test cohort.

## 5. From scores to action

A risk score is only useful if someone acts on it. The model flags the 20% of
students with the highest risk **within each module**. Each module team gets a
list it can work through, and a change in one module cannot fill the list for
the whole university.

This rule came out of the fairness audit (section 7): flagging the top 20%
across all modules let one over-scored module take too many places.

## 6. Calibration

Predicted risk matches observed risk well for most students. At the very top
(predicted risk above about 0.85) the model over-estimates: those students did
not pass about 65% of the time. The scores are best read as a priority order.
Calibration by module showed the largest error in module BBB in 2014 (mean
predicted 0.55, observed 0.36), which led to the finding below.

## 7. Fairness

Gender, age, area deprivation and disability are not model inputs. They are
used only to audit the model. For each group the audit reports the at-risk
rate, flag rate, recall, false positive rate, precision and mean score. Groups
with fewer than 50 students are shown without rates.

The first audit found that women who were not at risk were flagged far more
often than men (18.9% against 5.2%). Looking within modules showed the gap
was mostly not about gender. Module BBB, where most students are women, had a
lower at-risk rate in October 2014 than in earlier years, and the model
over-predicted risk there. Flagging within each module brought the false
positive rates to 10.8% and 8.1% and improved overall precision and recall.
Recall is now higher for men than for women (38.4% against 31.5%). No single
rule removes every gap, so both are reported.

## 8. What would come next in real use

- Retrain each year and check calibration by module each term.
- Track whether contacted students do better, ideally with a trial, since the
  model predicts risk but says nothing about what helps.
- Agree with student support staff and students how flags are used, and that
  they are never used to disadvantage a student.
