# AQORA model improvement experiments

All experiment selection and comparisons below use validation data only. Test labels were read for the final selected models after selection.

## Validation experiment log

| Task | Experiment | Validation metric | Before | After | Decision | Details |
|---|---|---:|---:|---:|---|---|
| regression | importance top 25, correlation below 0.95 | RMSE | 32.860002 | 32.926164 | rejected | 23 features remain after train-only absolute-correlation filtering |
| regression | importance top 50, correlation below 0.95 | RMSE | 32.860002 | 32.84369 | kept | 47 features remain after train-only absolute-correlation filtering |
| regression | importance top 100, correlation below 0.95 | RMSE | 32.860002 | 32.841469 | kept | 91 features remain after train-only absolute-correlation filtering |
| regression | importance top 164, correlation below 0.95 | RMSE | 32.860002 | 32.916672 | rejected | 141 features remain after train-only absolute-correlation filtering |
| classification | importance top 25, correlation below 0.95 | macro_F1 | 0.664862 | 0.663138 | rejected | 20 features remain after train-only absolute-correlation filtering |
| classification | importance top 50, correlation below 0.95 | macro_F1 | 0.664862 | 0.664144 | rejected | 43 features remain after train-only absolute-correlation filtering |
| classification | importance top 100, correlation below 0.95 | macro_F1 | 0.664862 | 0.664103 | rejected | 88 features remain after train-only absolute-correlation filtering |
| classification | importance top 164, correlation below 0.95 | macro_F1 | 0.664862 | 0.668512 | kept | 138 features remain after train-only absolute-correlation filtering |
| regression | per-city models with global fallback | RMSE | 32.860002 | 39.57446 | rejected |  |
| regression | 3 train-only KMeans city clusters | RMSE | 32.860002 | 31.662593 | eligible if best |  |
| classification | per-city models with global fallback | macro_F1 | 0.664862 | 0.572907 | rejected |  |
| classification | 3 train-only KMeans city clusters | macro_F1 | 0.664862 | 0.656479 | rejected |  |
| regression | simple average Ã‚Â· XGBoost Regressor, Random Forest, Lasso | RMSE | 32.860002 | 33.435995 | rejected |  |
| regression | time-aware OOF Ridge stack Ã‚Â· XGBoost Regressor, Random Forest, Lasso | RMSE | 32.860002 | 33.187166 | rejected |  |
| classification | simple average Ã‚Â· Random Forest Ã‚Â· balanced, XGBoost Classifier Ã‚Â· balanced, Logistic Regression Ã‚Â· unweighted | macro_F1 | 0.664862 | 0.686209 | eligible if best |  |
| classification | time-aware OOF Ridge stack Ã‚Â· Random Forest Ã‚Â· balanced, XGBoost Classifier Ã‚Â· balanced, Logistic Regression Ã‚Â· unweighted | macro_F1 | 0.664862 | 0.668897 | eligible if best |  |
| regression | multi-horizon t+1 | RMSE | 32.860002 | 32.860002 | diagnostic horizon; separate target |  |
| classification | multi-horizon t+1 | macro_F1 | 0.664862 | 0.664862 | diagnostic horizon; separate target |  |
| regression | multi-horizon t+2 | RMSE | 32.860002 | 45.467689 | diagnostic horizon; separate target |  |
| classification | multi-horizon t+2 | macro_F1 | 0.664862 | 0.534449 | diagnostic horizon; separate target |  |
| regression | multi-horizon t+3 | RMSE | 32.860002 | 49.996946 | diagnostic horizon; separate target |  |
| classification | multi-horizon t+3 | macro_F1 | 0.664862 | 0.487009 | diagnostic horizon; separate target |  |
| regression | 80% split-conformal interval for selected model | coverage | 0.8 | 0.825811 | calibrated on a held-out tail of training dates |  |
| regression | Optuna TPE, top two models, 8 trials | RMSE | 32.860002 | — | not run | Optuna is listed in requirements.txt, but is not installed and PyPI DNS resolution failed. |
| classification | Optuna TPE, top two models, 8 trials | macro_F1 | 0.664862 | — | not run | Optuna is listed in requirements.txt, but is not installed and PyPI DNS resolution failed. |
| regression | weather features | RMSE | 32.860002 | — | not run | No weather file was provided under ml/data/raw/. |
| classification | weather features | macro_F1 | 0.664862 | — | not run | No weather file was provided under ml/data/raw/. |

## Bayesian tuning

{
  "status": "not_run",
  "reason": "Optuna is not installed and the environment cannot reach PyPI; no randomized-search substitute was used.",
  "fixed_trials_requested": 8
}

## Multi-horizon validation

| Task | Horizon | Rows | Validation result |
|---|---:|---:|---|
| regression | t+1 | 7090 | RMSE=32.8600 |
| classification | t+1 | 7090 | macro_F1=0.6649 |
| regression | t+2 | 6993 | RMSE=45.4677 |
| classification | t+2 | 6993 | macro_F1=0.5344 |
| regression | t+3 | 6951 | RMSE=49.9969 |
| classification | t+3 | 6951 | macro_F1=0.4870 |

## Prediction intervals

{
  "calibration_method": "chronological split conformal; 80th percentile absolute residual",
  "calibration_train_date_start": "2018-03-15",
  "calibration_train_date_end": "2018-12-31",
  "calibration_rows": 4716,
  "nominal_coverage": 0.8,
  "interval_radius_AQI": 35.495697021484375,
  "validation_coverage": 0.8258110014104373,
  "validation_mean_width_AQI": 70.99139404296875
}

## Validation error analysis

{
  "city_errors": [
    {
      "City": "Ahmedabad",
      "rows": 230,
      "MAE": 53.79984893798828,
      "bias": -1.6364640609077785
    },
    {
      "City": "Gurugram",
      "rows": 362,
      "MAE": 34.00733812869583,
      "bias": 14.258040032992705
    },
    {
      "City": "Delhi",
      "rows": 355,
      "MAE": 29.674028960751816,
      "bias": 8.560460286744883
    },
    {
      "City": "Guwahati",
      "rows": 316,
      "MAE": 28.314334881456592,
      "bias": 3.8016640264776687
    },
    {
      "City": "Bhopal",
      "rows": 105,
      "MAE": 26.48571308680943,
      "bias": 2.0898631867908297
    },
    {
      "City": "Chandigarh",
      "rows": 120,
      "MAE": 25.08024682998657,
      "bias": 3.834160391489665
    },
    {
      "City": "Lucknow",
      "rows": 365,
      "MAE": 24.408605580787135,
      "bias": 8.424221592733305
    },
    {
      "City": "Jorapokhar",
      "rows": 320,
      "MAE": 24.06850982904434,
      "bias": -2.15936678647995
    },
    {
      "City": "Patna",
      "rows": 358,
      "MAE": 23.79241534185143,
      "bias": 0.27753171441275315
    },
    {
      "City": "Shillong",
      "rows": 72,
      "MAE": 23.405746195051407,
      "bias": 21.754679414961075
    },
    {
      "City": "Amritsar",
      "rows": 365,
      "MAE": 22.335752283383723,
      "bias": 2.4328934760942853
    },
    {
      "City": "Talcher",
      "rows": 333,
      "MAE": 21.891794187528593,
      "bias": 0.42695893754472247
    },
    {
      "City": "Brajrajnagar",
      "rows": 355,
      "MAE": 20.96745949328785,
      "bias": -4.354742216728103
    },
    {
      "City": "Kolkata",
      "rows": 365,
      "MAE": 19.414438002076867,
      "bias": -1.2520550348987318
    },
    {
      "City": "Chennai",
      "rows": 365,
      "MAE": 18.801661943409542,
      "bias": 0.839130234391722
    },
    {
      "City": "Visakhapatnam",
      "rows": 361,
      "MAE": 17.509856427475356,
      "bias": 0.40252409747432805
    },
    {
      "City": "Amaravati",
      "rows": 323,
      "MAE": 16.96777459490041,
      "bias": 2.1737456897463963
    },
    {
      "City": "Jaipur",
      "rows": 365,
      "MAE": 15.77952120010167,
      "bias": -0.8856039804955051
    },
    {
      "City": "Mumbai",
      "rows": 365,
      "MAE": 11.525398034918798,
      "bias": 0.1001955946830854
    },
    {
      "City": "Thiruvananthapuram",
      "rows": 359,
      "MAE": 10.675922871964223,
      "bias": 1.8606704669410472
    },
    {
      "City": "Hyderabad",
      "rows": 365,
      "MAE": 9.284822416958743,
      "bias": 2.7656475119394797
    },
    {
      "City": "Bengaluru",
      "rows": 365,
      "MAE": 8.276840084546233,
      "bias": -0.2560372548560574
    },
    {
      "City": "Coimbatore",
      "rows": 201,
      "MAE": 8.268915223838086,
      "bias": 2.1558393222182546
    }
  ],
  "season_errors": [
    {
      "season": "winter",
      "rows": 1708,
      "MAE": 26.11687432630838,
      "bias": 2.257092444623103
    },
    {
      "season": "post_monsoon",
      "rows": 1321,
      "MAE": 22.613003539461516,
      "bias": 1.5481954599130705
    },
    {
      "season": "pre_monsoon",
      "rows": 1690,
      "MAE": 21.48898311592418,
      "bias": 1.1278201921451727
    },
    {
      "season": "monsoon",
      "rows": 2371,
      "MAE": 15.386986496377123,
      "bias": 3.3149261828566945
    }
  ],
  "sudden_spike_definition": "absolute next-day AQI change >= 100 points from AQI on feature date",
  "sudden_spike_rows": 279,
  "sudden_spike_MAE": 82.80459386900762,
  "other_rows": 6784,
  "other_MAE": 18.125125662898117,
  "implications": [
    "Largest validation MAE is in Ahmedabad (53.80); city-specific calibration or richer local inputs may matter there.",
    "Largest seasonal validation MAE is in winter (26.12); errors vary with seasonal conditions.",
    "Abrupt AQI changes are harder to forecast than other days."
  ]
}

## Optional weather experiment

{
  "status": "not_run",
  "reason": "No weather file was provided under ml/data/raw/.",
  "expected_columns": [
    "Date",
    "City",
    "temperature",
    "humidity",
    "wind_speed",
    "rainfall"
  ]
}

## Final model selection and one-time test evaluation

Regression: **3 train-only city clusters** (validation RMSE 31.6626).
Classification: **simple averaging ensemble** (validation macro-F1 0.6862).

{
  "regression": {
    "n": 4516,
    "MAE": 19.053280612871223,
    "RMSE": 29.477118254437375,
    "R2": 0.8255818240319579,
    "MAPE_percent": 21.016859765264098,
    "mape_nonzero_n": 4516,
    "mape_zero_actual_n": 0,
    "conformal_80_interval_coverage": 0.8554030115146147
  },
  "classification": {
    "n": 4516,
    "accuracy": 0.7767936226749336,
    "macro_F1": 0.692791545149286,
    "weighted_F1": 0.7774020060023559,
    "per_class": {
      "Good": {
        "precision": 0.7733333333333333,
        "recall": 0.7490774907749077,
        "f1": 0.761012183692596,
        "support": 542
      },
      "Satisfactory": {
        "precision": 0.8071428571428572,
        "recall": 0.8470764617691154,
        "f1": 0.8266276517922458,
        "support": 2001
      },
      "Moderate": {
        "precision": 0.8133140376266281,
        "recall": 0.7370491803278688,
        "f1": 0.7733058135534916,
        "support": 1525
      },
      "Poor": {
        "precision": 0.5166163141993958,
        "recall": 0.59375,
        "f1": 0.5525040387722132,
        "support": 288
      },
      "Very Poor": {
        "precision": 0.6346153846153846,
        "recall": 0.7279411764705882,
        "f1": 0.678082191780822,
        "support": 136
      },
      "Severe": {
        "precision": 0.5909090909090909,
        "recall": 0.5416666666666666,
        "f1": 0.5652173913043478,
        "support": 24
      }
    },
    "confusion_matrix": [
      [
        406,
        133,
        3,
        0,
        0,
        0
      ],
      [
        117,
        1695,
        187,
        2,
        0,
        0
      ],
      [
        1,
        270,
        1124,
        123,
        5,
        2
      ],
      [
        1,
        1,
        65,
        171,
        47,
        3
      ],
      [
        0,
        0,
        3,
        30,
        99,
        4
      ],
      [
        0,
        1,
        0,
        5,
        5,
        13
      ]
    ],
    "confusion_matrix_labels": [
      "Good",
      "Satisfactory",
      "Moderate",
      "Poor",
      "Very Poor",
      "Severe"
    ],
    "accuracy_within_one_bucket": 0.9940212577502214,
    "quadratic_weighted_kappa": 0.8590588092243275
  }
}

Updated comparison table: `C:\Users\anaha\Desktop\AQORA\ml\reports\experiments\updated_comparison.json`
