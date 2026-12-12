# Equipment-specific freight model

This follow-up compares 12 fixed configurations on six expanding monthly checks, April-September 2025. The locked winner is three equipment-specific CatBoost models. Each uses 650 trees, depth 6, learning rate 0.055, L2 penalty 8 and seed 2026. The target is log rate per mile; predictions are converted back to dollars. The original shared-model submission remains at the repository root.

Mean monthly all-row dollar MAE improved from $158.09 to $150.13 (5.04%), with gains in five of six months. August regressed. On the original three reference windows the improvement is 1.40%, including an August-September regression. October was already examined; the follow-up comparison is exploratory. Neither evaluation establishes hidden-set accuracy.

## Reproduce

From the repository root with Python 3.10:

```powershell
python -m pip install -r requirements.lock.txt
python follow_up/verify_research.py
python follow_up/predict.py --input data/validation.csv --output follow_up/reproduced_predictions.csv
python evaluation/score.py --predictions follow_up/candidate_validation_predictions.csv --december-predictions follow_up/candidate_december_predictions.csv --output-dir follow_up/scorer_results
```

The checked-in model bundle permits immediate inference. Load only trusted joblib files. `verify_research.py` recomputes all monthly candidate metrics, checks row coverage and training-only preparation, verifies serialized inference, and checks hashes of the unchanged original submission.

To refit every candidate and regenerate all results:

```powershell
python follow_up/experiment.py --fresh
python follow_up/verify_research.py
python follow_up/summarize.py
python follow_up/build_report.py
```

Omit `--fresh` to reuse complete monthly checkpoints; reference comparisons and the final model are still refitted. The original baseline must remain unchanged because `provenance.json` records its hashes. Full fitting takes about 30 minutes on the development machine; runtime varies.

## Files and interpretation

- `PROTOCOL.json`: fixed candidate definitions, windows and stability screen.
- `experiment.py`: preparation, fitting, selection and final prediction generation.
- `candidate_model.joblib`: trained winner, using the importable `experiment.Candidate` class.
- `candidate_validation_predictions.csv`: latest 12,000-load output in template order.
- `candidate_december_predictions.csv`: latest 31 fixed-input December scenarios.
- `output/pdf/Freight_Follow_Up_Results.pdf`: latest report; read alongside the original report for the initial data audit and approach.
- `monthly_predictions.csv` and `monthly_metrics.csv`: every evaluation row and all 72 model-month metrics.
- `comparison_predictions.csv` and `reference_comparison.csv`: matching original-window comparisons.
- `RESULTS.md`: complete measured results, slices and limitations.

All test rows and all positive finite training labels are retained. Negative weights are treated as sign errors, an explicit assumption; missing weights use training-only equipment medians with a global fallback and a missingness flag. Quote-signal availability at pricing time still needs verification. The December template lacks coordinates and quote signal: coordinates are recovered from training city data and quote is fixed to the training lane/equipment median. Only weekday varies; the chart is a conditional scenario rather than a daily market forecast.

The paired seven-day block bootstrap describes observed-period variation under its resampling assumptions. It does not guarantee performance in future seasons. The supplied scorer checks output format and generates a chart; it does not expose hidden validation metrics.
