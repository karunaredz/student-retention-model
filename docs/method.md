# Methods

This document sets out the design of the study, the reasons for each choice,
and the references behind them. Results are in
[`reports/model_report.md`](../reports/model_report.md); the deployed model is
described in [`reports/model_card.md`](../reports/model_card.md). The reporting
follows the TRIPOD+AI checklist for prediction models where it applies
(Collins et al., 2024).

## 1. Prediction task

**Question.** At day 28 of a course presentation (the end of week 4), which
currently enrolled students will not pass the course?

**Outcome.** A final result of Fail or Withdrawn (coded 1) against Pass or
Distinction (coded 0). Withdrawal and failure are combined because both call for
the same response, an early offer of support. A finer outcome (time to
withdrawal) is a natural extension.

**Prediction day.** Week 4 balances two costs. Earlier, the model has little
information and discrimination is lower. Later, some students have already left
and there is less time to help. Section 3.2 of the report shows this trade-off
for weeks 2 to 16.

**Population.** Students registered before day 28 who had not withdrawn before
it. A student who left in week 2 cannot be contacted in week 4, and including
such students would inflate every metric.

## 2. Data and features

The data are the Open University Learning Analytics Dataset (Kuzilek et al.,
2017): anonymised records of 32,593 registrations on 22 presentations of seven
modules in 2013 and 2014, including daily click counts in the virtual learning
environment and assessment submissions. The companion repository
[learning-analytics-pipeline](https://github.com/karunaredz/learning-analytics-pipeline)
downloads, verifies, quality-checks and models these data; this study reads its
tables.

### 2.1 Temporal integrity

Leakage, the use of information that would not be available when the
prediction is made, is a leading cause of over-optimistic results in applied
machine learning (Kapoor and Narayanan, 2023). Every feature is therefore
computed in SQL with the prediction day as a parameter:

| Group | Features | Rule |
| --- | --- | --- |
| Background | prior attempts, credits studied, registration day, highest previous education, module | known at registration |
| Online activity | clicks before the start, clicks, active days, distinct resources, clicks in the last 14 days, days since last active | activity strictly before day 28 |
| Coursework | assessments due, submitted, missing, late; mean score | assessments due before day 28; submissions made before day 28 |

The tests insert activity and submissions after day 28 into a small warehouse
and check that no feature changes.

### 2.2 Protected characteristics

Gender, age band, area deprivation (IMD band) and declared disability are not
model inputs. They are kept only to audit the model (section 7). Leaving them out
does not make a model fair, since other features can carry the same
information, which is why the audit is needed.

## 3. Validation design

**Temporal hold-out.** The model is developed on the 2013 and February 2014
presentations and tested once on the October 2014 presentations (2014J). This
mirrors use: a model built on past cohorts is applied to a new one. A random
split would place students from the same course run in both sets and overstate
performance.

**Grouped cross-validation.** Within the development data, folds are formed by
course presentation, so a presentation is never split between fitting and
validation.

**Nested cross-validation.** Hyperparameters are tuned in an inner loop (three
grouped folds) inside each fold of an outer loop (five grouped folds). The outer
estimate therefore measures the whole procedure, tuning included, without the
optimism of reusing the same folds for selection and assessment (Varma and
Simon, 2006; Cawley and Talbot, 2010).

**Model families.** A prior-rate baseline, L2-penalised logistic regression and
histogram gradient boosting. Logistic regression is a strong, transparent
reference for tabular data of this size; gradient boosting allows non-linear
effects and interactions.

**Choice of model.** The simplest family whose outer AUC is within one standard
error of the best is chosen (Breiman et al., 1984; Hastie et al., 2009,
section 7.10). This guards against adopting a more complex model for a gain
within noise. The choice is made before the test cohort is examined.

## 4. From scores to action

Support teams can contact a limited number of students. The model flags the
top 20% of students by score **within each module**, so each module team
receives a list of fixed relative size. Section 7 explains why ranking within
modules was preferred to ranking across the whole university.

The capacity curve reports precision and recall from 5% to 50% capacity.
Decision curve analysis (Vickers and Elkin, 2006) reports net benefit,
NB(p_t) = TP/n − FP/n · p_t/(1 − p_t), where the threshold probability p_t
encodes how many unnecessary contacts are acceptable per student reached.

## 5. Statistical inference

| Quantity | Method |
| --- | --- |
| AUC | DeLong variance (DeLong et al., 1988) with the fast algorithm of Sun and Xu (2014); interval on the logit scale |
| Difference between two AUCs on the same students | DeLong test for correlated AUCs |
| Precision, recall, PR-AUC, Brier score, group differences | stratified nonparametric bootstrap, 1,000 replicates, resampling students within modules; percentile intervals (Efron and Tibshirani, 1993) |
| Proportions | Wilson score interval (Wilson, 1927) |
| Difference between two proportions | Newcombe hybrid score interval (Newcombe, 1998) |

Within each bootstrap replicate, the module thresholds are recomputed, so the
intervals for flag-based metrics include the uncertainty of the thresholds.

**Limitation.** The bootstrap treats students as independent within modules. It
does not capture variation between cohorts, which section 6 shows can be larger
than sampling variation. With seven modules, a cluster bootstrap over modules
would be unstable.

## 6. Calibration and dataset shift

### 6.1 Calibration

Out-of-fold scores are produced for all development students. Three mappings
from score to probability are compared by grouped cross-validation over these
scores: none, Platt scaling on the logit of the score (Platt, 1999), and
isotonic regression (Zadrozny and Elkan, 2002; Niculescu-Mizil and Caruana,
2005). The mapping with the lowest Brier score is kept. All three are monotone,
so the ranking, and hence who is flagged, is unchanged.

Calibration is assessed by the Brier score, log loss, expected calibration error
(equal-mass bins), and the calibration intercept and slope (Cox, 1958; Van
Calster et al., 2019). A slope below 1 means the predictions are too extreme.

### 6.2 Dataset shift

Shift between development and test cohorts is separated into two kinds
(Moreno-Torres et al., 2012):

- **Covariate shift**, a change in the inputs, which is visible on the
  prediction day. It is measured with the population stability index (PSI) for
  each feature and for the model score within each module. PSI below 0.10 is
  read as stable, 0.10 to 0.25 as moderate, and above 0.25 as large (Yurdakul,
  2018).
- **Prior shift**, a change in the at-risk rate, which is visible only after
  results. It is measured by module with Newcombe intervals.

When the test results showed poor calibration, the cause was traced to a change
in assessment design (report, section 5.1). Because that analysis used the test
cohort, the corrected feature definition is reported as a **post-hoc
sensitivity analysis**, not as the main result.

## 7. Fairness audit

For each group, the audit reports the at-risk rate, flag rate, recall (true
positive rate), false positive rate and precision. Differences from a reference
group (the largest group; the least deprived band for IMD) are given with
bootstrap intervals. Groups with fewer than 50 students are reported without
rates.

These measures map onto standard criteria: equal recall is equal opportunity,
equal recall and false positive rate together are equalised odds (Hardt et al.,
2016), and equal precision is predictive parity. When at-risk rates differ
between groups, these criteria cannot all hold at once for a calibrated score
(Kleinberg et al., 2017; Chouldechova, 2017). The audit therefore reports all
of them, and the report states which trade-off the chosen action rule makes.

## 8. Explanation

Two measures of reliance are reported. SHAP values (Lundberg and Lee, 2017;
Lundberg et al., 2020) split each score, on the log-odds scale, into additive
feature contributions; for a logistic model with independent features they
reduce to coefficient times centred value. Permutation importance (Breiman,
2001; Fisher et al., 2019) is the drop in held-out AUC when a feature is
shuffled. Agreement between the two rankings (Spearman's rho) indicates how
stable the explanation is. Neither measures a causal effect, and correlated
features share credit in ways that depend on the method.

An ablation study refits the model on each feature group alone and in
combination, and compares each with the full model by DeLong's test.

## 9. Reproducibility

- Fixed random seed (`config.SEED`) for models, bootstrap and SHAP sampling.
- Locked dependencies (`uv.lock`) and a pinned Python version.
- One command, `srm train`, regenerates every table, figure and document; all
  numbers in the report and model card are written from that run.
- Continuous integration runs linting and 50+ unit tests, builds the container
  and checks that the API answers.
- Raw data are never stored in the repository; the pipeline downloads and
  verifies them against a checksum.

## 10. What a deployment would add

- A pre-scoring check of score shift by module (section 6.2), with a hold on
  scoring when the PSI is large.
- Prospective validation of the graded-coursework feature definition.
- An evaluation of the intervention itself, ideally a randomised trial or a
  regression-discontinuity design around the flag threshold, since a risk model
  says nothing about whether contact helps.
- Agreement with students and staff on how flags are used and explained.

## References

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
https://doi.org/10.1023/A:1010933404324

Breiman, L., Friedman, J. H., Olshen, R. A., and Stone, C. J. (1984).
*Classification and Regression Trees*. Wadsworth.

Cawley, G. C., and Talbot, N. L. C. (2010). On over-fitting in model selection
and subsequent selection bias in performance evaluation. *Journal of Machine
Learning Research*, 11, 2079–2107.

Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias
in recidivism prediction instruments. *Big Data*, 5(2), 153–163.
https://doi.org/10.1089/big.2016.0047

Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024). TRIPOD+AI statement:
Updated guidance for reporting clinical prediction models that use regression or
machine learning methods. *BMJ*, 385, e078378.
https://doi.org/10.1136/bmj-2023-078378

Cox, D. R. (1958). Two further applications of a model for binary regression.
*Biometrika*, 45(3/4), 562–565.
https://doi.org/10.2307/2333203

DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the
areas under two or more correlated receiver operating characteristic curves: A
nonparametric approach. *Biometrics*, 44(3), 837–845.
https://doi.org/10.2307/2531595

Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
Chapman and Hall.

Fisher, A., Rudin, C., and Dominici, F. (2019). All models are wrong, but many
are useful: Learning a variable's importance by studying an entire class of
prediction models simultaneously. *Journal of Machine Learning Research*,
20(177), 1–81.
https://arxiv.org/abs/1801.01489

Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity in
supervised learning. *Advances in Neural Information Processing Systems*, 29.
https://arxiv.org/abs/1610.02413

Hastie, T., Tibshirani, R., and Friedman, J. (2009). *The Elements of
Statistical Learning* (2nd ed.). Springer.

Kapoor, S., and Narayanan, A. (2023). Leakage and the reproducibility crisis in
machine-learning-based science. *Patterns*, 4(9), 100804.
https://doi.org/10.1016/j.patter.2023.100804

Kleinberg, J., Mullainathan, S., and Raghavan, M. (2017). Inherent trade-offs in
the fair determination of risk scores. *Proceedings of the 8th Innovations in
Theoretical Computer Science Conference (ITCS)*, 43:1–43:23.
https://doi.org/10.4230/LIPIcs.ITCS.2017.43

Kuzilek, J., Hlosta, M., and Zdrahal, Z. (2017). Open University Learning
Analytics dataset. *Scientific Data*, 4, 170171.
https://doi.org/10.1038/sdata.2017.171

Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to
global understanding with explainable AI for trees. *Nature Machine
Intelligence*, 2(1), 56–67.
https://doi.org/10.1038/s42256-019-0138-9

Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model
predictions. *Advances in Neural Information Processing Systems*, 30.
https://arxiv.org/abs/1705.07874

Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). Model cards for model
reporting. *Proceedings of the Conference on Fairness, Accountability, and
Transparency*, 220–229.
https://doi.org/10.1145/3287560.3287596

Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., and
Herrera, F. (2012). A unifying view on dataset shift in classification.
*Pattern Recognition*, 45(1), 521–530.
https://doi.org/10.1016/j.patcog.2011.06.019

Newcombe, R. G. (1998). Interval estimation for the difference between
independent proportions: Comparison of eleven methods. *Statistics in Medicine*,
17(8), 873–890.
https://doi.org/10.1002/%28SICI%291097-0258%2819980430%2917:8%3C873::AID-SIM779%3E3.0.CO%3B2-I

Niculescu-Mizil, A., and Caruana, R. (2005). Predicting good probabilities with
supervised learning. *Proceedings of the 22nd International Conference on
Machine Learning*, 625–632.
https://doi.org/10.1145/1102351.1102430

Platt, J. (1999). Probabilistic outputs for support vector machines and
comparisons to regularized likelihood methods. In *Advances in Large Margin
Classifiers* (pp. 61–74). MIT Press.

Sun, X., and Xu, W. (2014). Fast implementation of DeLong's algorithm for
comparing the areas under correlated receiver operating characteristic curves.
*IEEE Signal Processing Letters*, 21(11), 1389–1393.
https://doi.org/10.1109/LSP.2014.2337313

Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., and Steyerberg,
E. W. (2019). Calibration: The Achilles heel of predictive analytics. *BMC
Medicine*, 17, 230.
https://doi.org/10.1186/s12916-019-1466-7

Varma, S., and Simon, R. (2006). Bias in error estimation when using
cross-validation for model selection. *BMC Bioinformatics*, 7, 91.
https://doi.org/10.1186/1471-2105-7-91

Vickers, A. J., and Elkin, E. B. (2006). Decision curve analysis: A novel method
for evaluating prediction models. *Medical Decision Making*, 26(6), 565–574.
https://doi.org/10.1177/0272989X06295361

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical
inference. *Journal of the American Statistical Association*, 22(158), 209–212.
https://doi.org/10.1080/01621459.1927.10502953

Yurdakul, B. (2018). *Statistical properties of population stability index*
(Doctoral dissertation). Western Michigan University.

Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate
multiclass probability estimates. *Proceedings of the 8th ACM SIGKDD
International Conference on Knowledge Discovery and Data Mining*, 694–699.
https://doi.org/10.1145/775047.775151
