# AQORA Model and Data Report

> Generated from the saved AQORA reports and model metadata by `python -m ml.generate_report`. No model was retrained and no metrics or plots were fabricated.

## Problem statement

AQORA forecasts next-day AQI as a regression value and predicts the next-day AQI bucket for Indian cities. It also provides general, rule-based daily health guidance. This report documents the dataset preparation, chronological evaluation, saved model comparisons, and unsupervised city analysis.

## Dataset description

The saved data summary identifies `city_day.csv` as input and `clean.csv` as the cleaned output. The unsupervised report records the data period as **2015-01-01 to 2020-07-01**, **29531** raw rows, and **26** retained cities. Retained cities: Ahmedabad, Aizawl, Amaravati, Amritsar, Bengaluru, Bhopal, Brajrajnagar, Chandigarh, Chennai, Coimbatore, Delhi, Ernakulam, Gurugram, Guwahati, Hyderabad, Jaipur, Jorapokhar, Kochi, Kolkata, Lucknow, Mumbai, Patna, Shillong, Talcher, Thiruvananthapuram, Visakhapatnam.

The input follows the Indian city-day AQI format and includes date, city, AQI/AQI bucket, and pollutant readings. The model feature set uses AQI plus PM2.5, PM10, NO2, SO2, CO, and O3 histories.

## Cleaning steps

- The saved run reports 29531 input rows, 29531 unique valid rows before city filtering, 29531 cleaned rows, and 0 inserted calendar-day rows.

- Configured thresholds were column missing fraction strictly above 0.8 and minimum 30 unique observations per city; forward fill was limited to 3 consecutive days.

- The run retained 26 cities and dropped 0. Dropped columns: none; dropped cities: none.

- Short gaps were forward-filled within each city from prior values; longer gaps remained missing. The data report records 0 AQI bucket mismatches across 24307 compared rows before recomputing labels from the configured official ranges.

![Saved missingness heatmap by city](eda/missingness_heatmap.png)

![Saved AQI distribution](eda/aqi_distribution.png)

## Feature engineering and leakage checks

Features include lags, shifted rolling summaries, AQI/pollutant differences and percentage changes, calendar cycles and seasonal flags, city representation, and the PM2.5/PM10 ratio. The feature validation report status is **passed**: 164 features, 12 sampled rows, 12 batch/single-row matches, and 12 future-perturbation checks. `features_after_day_t_used` is `False`.

All rolling features are formed after shifting the series so the row for day *t* only uses information available through *t*. The online/batch comparison and future perturbation checks are the saved tests used to detect a mismatch or look-ahead leakage.

## Split strategy and leakage prevention

Rows are grouped across cities by target date (`target_date = feature Date + 1 day`) and are not shuffled. all cities together by target date; no row shuffling. The 2020 test data includes the COVID-19 lockdown period; its saved date range is limited to the observations available in the prepared dataset.

| Split | Target date start | Target date end | Rows |
| --- | --- | --- | --- |
| train | 2015-01-02 | 2018-12-31 | 13558 |
| validation | 2019-01-01 | 2019-12-31 | 7090 |
| test | 2020-01-01 | 2020-07-01 | 4516 |

Baseline tuning/evaluation protocol records training-only expanding `TimeSeriesSplit` with 5 folds. Model search uses 3 folds for regression and 3 for classification, on training dates only. Validation selects models; test is held out for final comparison and is not used to choose winners.

## Baselines

Regression baselines are persistence, a 7-day rolling mean, and the global training mean. Classification baselines are the majority class and persistence. These provide simple reference points for interpreting trained model scores.

### Regression baselines

| Split | Baseline | n | MAE | RMSE | R2 | MAPE_percent |
| --- | --- | --- | --- | --- | --- | --- |
| validation | persistence | 7063 | 25.771202038793714 | 51.79328104580219 | 0.706862091654737 | 18.26798803084199 |
| validation | 7-day rolling mean | 6908 | 34.222061378112336 | 60.09910882045953 | 0.6064010878566437 | 25.1698868561174 |
| validation | global mean | 7090 | 85.72295325874667 | 100.1536230998653 | -0.09807204346259857 | 89.80266126338383 |
| test | persistence | 4498 | 18.26945309026234 | 37.17437548869726 | 0.7224894769382574 | 15.526548505022376 |
| test | 7-day rolling mean | 4394 | 23.728330840756875 | 41.32793326391001 | 0.6571465374261218 | 22.175608946187022 |
| test | global mean | 4516 | 84.13642022967035 | 93.72598716351838 | -0.7633630636297863 | 124.19837705589065 |
| test Jan-Feb 2020 | persistence | 1422 | 29.109001406469762 | 53.141407038706134 | 0.6471166521455605 | 18.32164248226787 |
| test Jan-Feb 2020 | 7-day rolling mean | 1394 | 36.87671654027464 | 55.961145418084214 | 0.6072399449752262 | 26.136651094874875 |
| test Jan-Feb 2020 | global mean | 1427 | 76.63598495001825 | 90.81316505529506 | -0.029600298181028828 | 65.27767794684262 |
| test Apr-May 2020 | persistence | 1532 | 11.274151436031332 | 18.481661223130878 | 0.7939444100554613 | 12.792930744606808 |
| test Apr-May 2020 | 7-day rolling mean | 1497 | 14.350510544899322 | 21.979123686848798 | 0.7084065574330363 | 17.80871935030493 |
| test Apr-May 2020 | global mean | 1538 | 87.70259364429774 | 94.73864052278424 | -4.420342622288718 | 152.9798030508052 |

![Saved baseline comparison table](baselines_table.png)

### Classification baselines

| Split | Baseline | n | Accuracy | Macro-F1 | Weighted-F1 | Within one bucket | Quadratic weighted kappa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | majority class | 7090 | 0.3613540197461213 | 0.08847907169498549 | 0.19183360932232962 | 0.8400564174894217 | 0.0 |
| validation | persistence | 6993 | 0.713999713999714 | 0.6589129549503943 | 0.7139652789758671 | 0.9881309881309881 | 0.8585224862353871 |
| test | majority class | 4516 | 0.33768821966341894 | 0.08414721624455113 | 0.17049314185953118 | 0.8445527015057573 | 0.0 |
| test | persistence | 4488 | 0.7778520499108734 | 0.6907961439971698 | 0.7781092423826684 | 0.9937611408199644 | 0.8550543965015335 |

## Models, tuning, and selection

Regression candidates are read from the saved regression report. Search used RandomizedSearchCV with sklearn TimeSeriesSplit folds over unique training target dates only. with 5 randomized configurations and 3 time-series folds; selection criterion: RMSE. The saved validation winner is **XGBoost Regressor**.

Classification candidates are read from the saved classification report. Search used RandomizedSearchCV using expanding TimeSeriesSplit folds over unique training target dates. with 2 randomized configurations and 3 time-series folds. Weighted/unweighted variants compared where supported. Balanced sample weights are computed inside each estimator fit, including each training fold. No SMOTE used. The saved validation winner is **Random Forest · balanced**.

Test-use notes from the saved reports: regression — All fitted candidates were scored once after validation winner selection to satisfy the comparison report; no test-based tuning or selection.; classification — Each tuned variant was scored once after selection for the required comparison table; no test-based tuning..

Unavailable model variants recorded by the reports: LightGBM (not installed).

Optuna experiment status: not_run — Optuna is not installed and the environment cannot reach PyPI; no randomized-search substitute was used.

The later validation experiment selection records regression: **3 train-only city clusters**; classification: **simple averaging ensemble**. These experiment selections are reported separately from the Block 5/6 comparison winners shown in Model Insights.

## Regression results

Saved validation winner: **XGBoost Regressor**. Validation: n=7090, MAE=21.278731916720844, RMSE=32.86000220759363, R2=0.8817958615684058, MAPE_percent=17.465375300788054. Test: n=4516, MAE=17.398245690035758, RMSE=27.510565130149484, R2=0.8480779833297156, MAPE_percent=19.36690956351835.

Validation persistence comparison: XGBoost Regressor validation RMSE=32.860 vs persistence=51.793 (36.56% lower error). Top validation results: XGBoost Regressor=32.860, Random Forest=34.798, Lasso=38.252, Ridge=38.391, Linear Regression=38.407.

| Model | Validation MAE | Validation RMSE | Validation R2 | Validation MAPE_percent | Test MAE | Test RMSE | Test R2 | Test MAPE_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistence (baseline) | 25.771202038793714 | 51.79328104580219 | 0.706862091654737 | 18.26798803084199 | 18.26945309026234 | 37.17437548869726 | 0.7224894769382574 | 15.526548505022376 |
| 7-day rolling mean (baseline) | 34.222061378112336 | 60.09910882045953 | 0.6064010878566437 | 25.1698868561174 | 23.728330840756875 | 41.32793326391001 | 0.6571465374261218 | 22.175608946187022 |
| global mean (baseline) | 85.72295325874667 | 100.1536230998653 | -0.09807204346259857 | 89.80266126338383 | 84.13642022967035 | 93.72598716351838 | -0.7633630636297863 | 124.19837705589065 |
| Linear Regression | 23.34637013679941 | 38.407392956059965 | 0.8385168684162174 | 19.576385156087028 | 20.034930519176953 | 30.258504777594553 | 0.8162122249710693 | 21.879282594988776 |
| Ridge | 23.345139956110092 | 38.39139293151474 | 0.8386513839714279 | 19.575259402995474 | 20.04733214238785 | 30.254355592420524 | 0.8162626251632404 | 21.90254647546396 |
| Lasso | 23.074121151111814 | 38.25237106060019 | 0.8398178106895086 | 19.00127976176066 | 19.458725937434068 | 29.38873617395226 | 0.8266261819543318 | 20.768915510719697 |
| ElasticNet | 23.80263480405591 | 38.83428365183736 | 0.8349072118262855 | 19.978041140945724 | 20.49652753780302 | 30.076914265447307 | 0.8184115386724843 | 22.652119842773015 |
| SVR (RBF) | 25.95645833784056 | 41.44994287147045 | 0.8119188039363159 | 21.41009948365981 | 19.599531627761518 | 31.445139794508293 | 0.8015145151201745 | 21.355091970880675 |
| Random Forest | 22.83666838390479 | 34.797530470151024 | 0.8674455375395513 | 19.505847914441595 | 18.768160525880322 | 29.056579201725466 | 0.830523041676516 | 22.28104117997325 |
| Gradient Boosting | 27.939379750560622 | 40.492280126684875 | 0.8205092920193968 | 24.83420900028538 | 23.595495307582503 | 33.95883275915921 | 0.7685126830364781 | 30.620060261771908 |
| XGBoost Regressor | 21.278731916720844 | 32.86000220759363 | 0.8817958615684058 | 17.465375300788054 | 17.398245690035758 | 27.510565130149484 | 0.8480779833297156 | 19.36690956351835 |

![Saved regression model comparison chart](regression/model_comparison.png)

![Saved test predicted versus actual AQI chart](regression/predicted_vs_actual_test.png)

![Saved test residual diagnostics](regression/test_residual_diagnostics.png)

![Saved validation permutation importance](regression/permutation_importance_validation.png)

![Saved XGBoost feature importance](regression/feature_importance_xgboost_regressor.png)

![Saved regression learning curve](regression/learning_curve.png)

## Classification results

Saved validation winner: **Random Forest · balanced**. Validation: n=7090, accuracy=0.7018335684062059, macro_F1=0.664862079464915, weighted_F1=0.7039984358216618, accuracy_within_one_bucket=0.9853314527503526, quadratic_weighted_kappa=0.8655990243603026. Test: n=4516, accuracy=0.7524357838795395, macro_F1=0.6795222383240563, weighted_F1=0.7553853866885208, accuracy_within_one_bucket=0.9926926483613817, quadratic_weighted_kappa=0.8511146040904898.

| Model | Validation accuracy | Validation macro_F1 | Validation weighted_F1 | Validation accuracy_within_one_bucket | Validation quadratic_weighted_kappa | Test accuracy | Test macro_F1 | Test weighted_F1 | Test accuracy_within_one_bucket | Test quadratic_weighted_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority class (baseline) | 0.3613540197461213 | 0.08847907169498549 | 0.19183360932232962 | 0.8400564174894217 | 0.0 | 0.33768821966341894 | 0.08414721624455113 | 0.17049314185953118 | 0.8445527015057573 | 0.0 |
| persistence (baseline) | 0.713999713999714 | 0.6589129549503943 | 0.7139652789758671 | 0.9881309881309881 | 0.8585224862353871 | 0.7778520499108734 | 0.6907961439971698 | 0.7781092423826684 | 0.9937611408199644 | 0.8550543965015335 |
| Logistic Regression · unweighted | 0.7258110014104372 | 0.6408514594973009 | 0.7190539006811324 | 0.991114245416079 | 0.8671382088571841 | 0.7375996457041629 | 0.5965457814473463 | 0.726537498814754 | 0.9931355181576617 | 0.8169216707828065 |
| Linear SVM · unweighted | 0.6447108603667137 | 0.4637964701815383 | 0.606267662054977 | 0.9688293370944993 | 0.7887031915352306 | 0.604074402125775 | 0.3947557629187651 | 0.5547510999542385 | 0.9798494242692648 | 0.6992641238112901 |
| SVC RBF · unweighted | 0.6895627644569816 | 0.534986356193292 | 0.66453409399082 | 0.9837799717912553 | 0.8290708243262597 | 0.6853410097431355 | 0.504147345652804 | 0.6400659435118149 | 0.9929140832595217 | 0.7677844931999771 |
| Random Forest · unweighted | 0.7159379407616361 | 0.6311510105914518 | 0.7091117095272069 | 0.9882933709449929 | 0.8614882353903521 | 0.7553144375553588 | 0.6549871828884486 | 0.7495702415646481 | 0.9931355181576617 | 0.8335846423786756 |
| Gradient Boosting · unweighted | 0.6396332863187588 | 0.5234274876812276 | 0.6224576021359715 | 0.9692524682651622 | 0.7916665697336593 | 0.6970770593445527 | 0.5385126217427788 | 0.6834507807299802 | 0.9802922940655447 | 0.7614228908656637 |
| Logistic Regression · balanced | 0.6840620592383639 | 0.6373180976899032 | 0.6900720126542856 | 0.9829337094499295 | 0.860156842204318 | 0.7183348095659876 | 0.5882556611363192 | 0.721642201694914 | 0.9913640389725421 | 0.82638393260917 |
| Linear SVM · balanced | 0.6275035260930889 | 0.5290828846291984 | 0.6226395986828791 | 0.9681241184767277 | 0.8109805455637034 | 0.6020814880425155 | 0.4381295749728171 | 0.5940783552501341 | 0.9723206377325067 | 0.735038050752316 |
| SVC RBF · balanced | 0.6349788434414668 | 0.5896236708409462 | 0.6449530954088633 | 0.9655853314527504 | 0.8088361155396018 | 0.6744906997342781 | 0.5889239269963293 | 0.68102593442278 | 0.9842781222320638 | 0.7917709247933813 |
| Random Forest · balanced | 0.7018335684062059 | 0.664862079464915 | 0.7039984358216618 | 0.9853314527503526 | 0.8655990243603026 | 0.7524357838795395 | 0.6795222383240563 | 0.7553853866885208 | 0.9926926483613817 | 0.8511146040904898 |
| Gradient Boosting · balanced | 0.6126939351198871 | 0.5777228311186041 | 0.6159273471291186 | 0.967277856135402 | 0.8210259778182819 | 0.6778122232063774 | 0.6005607866793824 | 0.6819418070831016 | 0.978963684676705 | 0.8031661508027637 |
| KNN | 0.6214386459802539 | 0.48839117566210904 | 0.6028544287575534 | 0.9706629055007052 | 0.7860359536675416 | 0.6180248007085917 | 0.4269818987397289 | 0.5920697439197261 | 0.983392382639504 | 0.7090858382552772 |
| XGBoost Classifier · unweighted | 0.7077574047954867 | 0.6243603453454133 | 0.6962162613366367 | 0.9832157968970381 | 0.8499109118454756 | 0.7493356953055802 | 0.6310358577852956 | 0.7393924209586317 | 0.9898139946855624 | 0.8222721289425898 |
| XGBoost Classifier · balanced | 0.6887165021156558 | 0.6518266984506859 | 0.6911095872043095 | 0.9844851904090268 | 0.8640295339298264 | 0.7420283436669619 | 0.6713394443383506 | 0.7451518857616909 | 0.9918069087688219 | 0.8496358822898381 |

### Per-class test metrics

| Bucket | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Good | 0.6988727858293076 | 0.8007380073800738 | 0.7463456577815993 | 542 |
| Satisfactory | 0.8104674796747967 | 0.7971014492753623 | 0.8037288989669942 | 2001 |
| Moderate | 0.7961595273264401 | 0.7068852459016394 | 0.7488711358110455 | 1525 |
| Poor | 0.46547314578005117 | 0.6319444444444444 | 0.5360824742268041 | 288 |
| Very Poor | 0.6174496644295302 | 0.6764705882352942 | 0.6456140350877193 | 136 |
| Severe | 0.5151515151515151 | 0.7083333333333334 | 0.5964912280701754 | 24 |

### One-vs-rest test AUC

| Bucket | Test ROC AUC | Test average precision | Support |
| --- | --- | --- | --- |
| Good | 0.9661603466814739 | 0.7921239313237834 | 542 |
| Satisfactory | 0.9069086729001306 | 0.8775123302201526 | 2001 |
| Moderate | 0.9122472335037901 | 0.8259331570633456 | 1525 |
| Poor | 0.9420160241248818 | 0.5013012002897419 | 288 |
| Very Poor | 0.9856970185334407 | 0.6563928629091293 | 136 |
| Severe | 0.9635416666666667 | 0.634136270716192 | 24 |

### Best classifier test confusion matrix (counts)

Rows are actual buckets and columns are predicted buckets; counts are taken directly from `classification_report.json`.

| Actual \ Predicted | Good | Satisfactory | Moderate | Poor | Very Poor | Severe |
| --- | --- | --- | --- | --- | --- | --- |
| Good | 434 | 102 | 6 | 0 | 0 | 0 |
| Satisfactory | 184 | 1595 | 216 | 6 | 0 | 0 |
| Moderate | 3 | 268 | 1078 | 170 | 4 | 2 |
| Poor | 0 | 2 | 51 | 182 | 48 | 5 |
| Very Poor | 0 | 0 | 3 | 32 | 92 | 9 |
| Severe | 0 | 1 | 0 | 1 | 5 | 17 |

### Saved classification figures

![Saved classifier comparison chart](classification/model_comparison.png)

![Saved best model confusion matrix](classification/confusion_best_model.png)

![Saved persistence baseline confusion matrix](classification/confusion_persistence_baseline.png)

![Saved one-vs-rest ROC curves](classification/roc_one_vs_rest_test.png)

![Saved precision-recall curves](classification/precision_recall_one_vs_rest_test.png)

![Saved best tree feature importance](classification/tree_feature_importance.png)

![Saved SHAP summary for best tree model](classification/shap_summary_best_tree.png)

![Saved classification learning curve](classification/learning_curve.png)

## Error analysis

City and season breakdowns below are the saved **validation** analysis, not test-set recalculations.

| City | Rows | MAE | Bias |
| --- | --- | --- | --- |
| Ahmedabad | 230 | 53.79984893798828 | -1.6364640609077785 |
| Gurugram | 362 | 34.00733812869583 | 14.258040032992705 |
| Delhi | 355 | 29.674028960751816 | 8.560460286744883 |
| Guwahati | 316 | 28.314334881456592 | 3.8016640264776687 |
| Bhopal | 105 | 26.48571308680943 | 2.0898631867908297 |

| Season | Rows | MAE | Bias |
| --- | --- | --- | --- |
| winter | 1708 | 26.11687432630838 | 2.257092444623103 |
| post_monsoon | 1321 | 22.613003539461516 | 1.5481954599130705 |
| pre_monsoon | 1690 | 21.48898311592418 | 1.1278201921451727 |
| monsoon | 2371 | 15.386986496377123 | 3.3149261828566945 |

The saved spike definition is `absolute next-day AQI change >= 100 points from AQI on feature date`. The report records 279 spike rows with MAE 82.80459386900762, versus 6784 other rows with MAE 18.125125662898117.

Saved interpretation: Largest validation MAE is in Ahmedabad (53.80); city-specific calibration or richer local inputs may matter there. Largest seasonal validation MAE is in winter (26.12); errors vary with seasonal conditions. Abrupt AQI changes are harder to forecast than other days.

## Unsupervised city analysis

The saved unsupervised report covers 26 cities over 2015-01-01 to 2020-07-01. The clustering run selected k=5 by maximum-distance elbow on inertia; silhouette also reported; silhouette’s best k was 3 with score 0.20569527718159644. Isolation Forest flagged 299 days across 26 cities. The saved event-check note: Among the top 10 anomalies per city, 14 fall within seven days of the listed Diwali dates. This is a temporal overlap check only; it does not establish that Diwali caused the anomaly. Anomalies outside that window may reflect weather, local emissions, measurement issues, or other events..

![Saved city cluster PCA plot](unsupervised/city_clusters_pca.png)

![Saved anomaly plots for selected cities](unsupervised/anomalies_top_cities.png)

## Limitations

- **Coverage:** the prepared data spans 2015-01-01 to 2020-07-01 and contains 26 kept cities. City-specific record counts vary in `data_summary.json`; dropped cities: none.

- **Temporal shift:** The 2020 test set includes the COVID-19 lockdown period; test metrics are also broken out for Jan-Feb 2020 and Apr-May 2020 to show distribution shift.

- **Weather:** No weather file was provided under ml/data/raw/.

- **Optional learners/search:** LightGBM (not installed) Optuna is not installed and the environment cannot reach PyPI; no randomized-search substitute was used.

- **Scope:** these are historical, dataset-based forecasts. They do not guarantee current neighborhood exposure; the optional live data source is not implemented until a provider is selected.

## Saved model artifacts

Metadata records 139 regression feature columns and 164 classification feature columns. The saved interval metadata is {"calibration_method": "chronological split conformal; 80th percentile absolute residual", "calibration_rows": 4716, "calibration_train_date_end": "2018-12-31", "calibration_train_date_start": "2018-03-15", "interval_radius_AQI": 35.495697021484375, "nominal_coverage": 0.8}.

## Future work

- Add a weather file with the documented columns and rerun the validation-only weather experiment before retaining those features.

- Extend the reference dataset beyond its saved end date and rerun the chronological evaluation to measure post-lockdown performance.

- Revisit high-error city and sudden-spike cases using additional local or meteorological inputs, then select changes on validation data before a one-time test evaluation.

- Install optional learners/search packages where available and rerun the same saved-report workflow; preserve the current baseline and split rules.

## Artifact provenance

All result tables and narrative values above are loaded from `data_summary.json`, `feature_validation.json`, `baselines.json`, `regression/regression_report.json`, `classification/classification_report.json`, `unsupervised/unsupervised_summary.json`, `experiments/experiments.json`, and `ml/models/final_models_metadata.json`. Linked figures are the corresponding saved PNGs in this report directory.

