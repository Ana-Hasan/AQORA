# AQORA Viva Q&A

> Answers use the saved AQORA reports. Values are not recomputed for this document.

## 1. Why use a time-based split instead of a random split?

Air-quality data is ordered over time. A random split could train on later dates and evaluate on earlier ones, overstating future performance. This run assigns rows by target date with no shuffling: train 2015-01-02–2018-12-31, validation 2019-01-01–2019-12-31, and test 2020-01-01–2020-07-01.

**Report:** `baselines.json`

## 2. Why include persistence as a baseline?

Persistence asks whether a complex model improves on simply carrying today’s AQI forward. Regression validation persistence RMSE was 51.79328104580219; the saved XGBoost Regressor validation RMSE was 32.86000220759363. This makes the model’s improvement measurable against a simple operational reference.

**Report:** `regression_report.json`

## 3. Why report macro-F1 for classification?

The six AQI buckets have different supports, so accuracy or weighted-F1 can be dominated by common buckets. Macro-F1 gives each class equal weight. The saved classifier validation macro-F1 is 0.664862079464915 and test macro-F1 is 0.6795222383240563.

**Report:** `classification_report.json`

## 4. What is data leakage, and how did you check for it?

Leakage is using information unavailable at forecast time, such as future AQI in a rolling feature. Features are calculated from history through day t, and the saved validation report shows 12 future-perturbation checks, 12 single-row parity checks, and `features_after_day_t_used=False`.

**Report:** `feature_validation.json`

## 5. Why was XGBoost selected for regression?

The saved comparison chooses the lowest validation RMSE. XGBoost Regressor scored 32.86000220759363 on validation, compared with persistence at 51.79328104580219. Selection is based on validation, not the test score.

**Report:** `regression_report.json`

## 6. What does the classifier confusion matrix show?

It counts actual buckets by predicted buckets on the held-out test set. The saved Random Forest · balanced test matrix has 4516 rows; its diagonal represents exact bucket matches, while off-diagonal cells show which categories were confused. The associated test accuracy is 0.7524357838795395.

**Report:** `classification_report.json`

## 7. Why keep both validation and test sets?

Validation is used to select models and tune choices; test is held out to estimate final performance after selection. Saved report counts are 7090 validation rows and 4516 test rows. The model reports state that test metrics were not used to select the winner.

**Report:** `baselines.json`

## 8. Why use lagged and rolling features?

They summarize recent city-specific AQI and pollutant history, and calendar cycles encode recurring patterns. Rolling values are shifted before aggregation. The saved feature validation reports 164 features and confirms that no feature after day t was used.

**Report:** `feature_validation.json`

## 9. How are missing readings handled?

The saved cleaning threshold forward-fills a maximum of 3 consecutive missing days using prior values within the same city. Longer gaps remain missing. The run retained 26 cities and dropped 0 cities under its configured minimum-record rule.

**Report:** `data_summary.json`

## 10. What does the classification result say beyond accuracy?

For the saved test set, Random Forest · balanced has accuracy 0.7524357838795395, macro-F1 0.6795222383240563, weighted-F1 0.7553853866885208, within-one-bucket accuracy 0.9926926483613817, and quadratic weighted kappa 0.8511146040904898.

**Report:** `classification_report.json`

## 11. What temporal limitation affects the test result?

The saved dataset covers 2015-01-01 through 2020-07-01; the test split covers 2020-01-01 through 2020-07-01. The baseline report explicitly notes that 2020 includes the COVID-19 lockdown period, so that test distribution may differ from ordinary periods.

**Report:** `baselines.json and unsupervised_summary.json`

## 12. What did the error analysis find?

The saved validation error analysis records 279 sudden-spike rows with MAE 82.80459386900762, versus MAE 18.125125662898117 on other rows. It also reports city and season slices; these are validation diagnostics, not new test metrics.

**Report:** `experiments.json`

## 13. Did adding weather features help?

No weather experiment was run because No weather file was provided under ml/data/raw/.. No score was imputed. A supplied weather file must be tested under the same chronological, no-leakage rules.

**Report:** `experiments.json`

## 14. What did city clustering find?

The saved unsupervised analysis contains 26 cities. Its elbow selection chose k=5; the highest saved silhouette was at k=3 with score 0.20569527718159644. The report also saved per-cluster descriptions and a PCA figure.

**Report:** `unsupervised_summary.json`

## 15. Did the later classifier ensemble experiment improve validation?

The saved experiment entry records validation macro-F1 moving from 0.664862 to 0.686209; its recorded decision is `eligible if best`, and the saved final-selection record names `simple averaging ensemble`. This is a validation result; no test score is substituted here.

**Report:** `experiments.json`
