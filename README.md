# Freight rate prediction

Predicts the 12,000 November-December loads using the supplied January-October development data.

- [Report](output/pdf/Freight_Rate_Report.pdf)
- [Validation predictions](validation_predictions.csv)
- [Fixed December predictions](december_predictions.csv)

## Latest follow-up

The latest evaluated candidate trains a separate CatBoost model for Dry Van, Flatbed and Reefer. Its code, report and predictions are in `follow_up/`; the original baseline below remains unchanged for reproducible comparison.

- [Latest report](follow_up/output/pdf/Freight_Follow_Up_Results.pdf)
- [Latest 12,000-load predictions](follow_up/candidate_validation_predictions.csv)
- [Latest fixed December predictions](follow_up/candidate_december_predictions.csv)
- [Experiment and inference commands](follow_up/README.md)
- [Full comparison results](follow_up/RESULTS.md)

Across six expanding monthly checks (April-September), mean all-row dollar MAE fell from **$158.09 to $150.13 (5.04%)**, improving five of six months. August worsened. On the original three reference windows the reduction is **1.40%**, including a regression on August-September. October was previously examined and its follow-up comparison is exploratory. These are development results; hidden November-December accuracy is unknown.

The latest candidate and original submission have separate paths to prevent mixing their reports or prediction files.

## Original baseline results

| Window | MAE ($) | MAPE | RMSE ($) |
| --- | ---: | ---: | ---: |
| Train Jan-May; test Jun-Jul | 117.19 | 4.33% | 668.86 |
| Train Jan-Jul; test Aug-Sep | 123.32 | 5.73% | 620.04 |
| October audit | 95.93 | 4.44% | 645.91 |
| October lane/equipment median baseline | 151.91 | 6.98% | 689.84 |

Metrics include every test row. October was excluded from model selection. Hidden validation accuracy is not available; the provided scorer validates output files and generates the required chart.

## Reproduce

Python 3.10 was used. From this repository root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.analyze
.\.venv\Scripts\python.exe evaluation/score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Rebuild the report and run tests after training:

```powershell
.\.venv\Scripts\python.exe report/build_report.py
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux/macOS, use `.venv/bin/python`. Training takes several minutes. Original data and the supplied scorer are included unchanged. The archive's hyphenated filenames are retained. The model binary is generated locally rather than committed.

For inference with the trained artifact:

```powershell
.\.venv\Scripts\python.exe -m src.predict --input data/validation.csv --output predictions.csv
```

## Approach

Two expanding time windows compare a quote-scaled baseline, robust additive splines, CatBoost, market-feature ablations and a fixed spline/CatBoost blend. Mean all-row dollar MAE selects the model before October is evaluated. The final fit then uses all 48,000 labelled loads.

The submitted model is CatBoost: 650 trees, depth 6, learning rate 0.055, L2 penalty 8, seed 2026 and four CPU threads. It fits absolute error on log(posted_rate / distance). Exponentiating and multiplying by road distance recovers a positive dollar rate. Training loss is in log rate per mile; selection is on dollar MAE.

Features include equipment, quote signal, weight, weight missingness, log road distance, endpoint coordinates, log great-circle distance, clipped road/air-distance ratio and weekday. Load IDs, city IDs, month and an extrapolated time trend are excluded. Preprocessing statistics are fitted only on each training fold.

Development has 292 negative weights and 300 missing weights. Absolute value treats negatives as sign errors; missing values use training-equipment medians with a global fallback and an indicator. This sign correction is an assumption. All labels remain in training and reported metrics.

Adding market index improved one selection window and worsened the next. CatBoost without it had the lowest mean MAE: $120.25 versus $121.94 with it. Full comparisons and report inputs are in artifacts/.

## December scenario and limitations

The fixed chart template omits coordinates and quote signal. Coordinates are recovered from labelled city data; quote is held at the training lane/equipment median, based on 21 matching loads. Only weekday changes, producing $779.78-$786.12 across the month. This is a conditional fixed-input scenario, not a forecast of daily market movement. The official candidate_december.png is embedded in the report.

Eight cities are absent from development; 1,447 final rows touch one. Coordinate features do not establish reliable extrapolation to those places. Quote-signal availability at pricing time must also be verified before real deployment.

Large residuals are retained: October median absolute error is $21.19 and its 99th percentile is $1,779.96. The heavy tail raises RMSE. A day-bootstrap MAE interval describes variation within October, not uncertainty about a future regime. The report details these limits and the validation design.
