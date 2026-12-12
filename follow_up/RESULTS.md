# Freight-model follow-up results

The locked candidate passed the fixed stability screen and its family-adjusted bootstrap interval excludes zero improvement. This supports an observed-period validation gain, not a guarantee of future accuracy.

Locked winner: **cat_equipment**. Relative mean monthly MAE reduction: **5.04%**. Improved months: **5/6**.

## What was fixed before the run

Six expanding monthly checks cover April through September 2025. Models train only on earlier dates. Every evaluation label is retained. No test fold is used for early stopping. The primary metric is the unweighted mean monthly dollar MAE. The candidate list and thresholds are in PROTOCOL.json. This is development research prompted by an external comparison; the data is not a newly acquired independent test set.

## Selection results

| Candidate | Mean MAE | Mean MAPE | MAE reduction |
| --- | --- | --- | --- |
| cat_equipment | $150.13 | 6.82% | 5.04% |
| cat_quote_dollar_weight | $155.73 | 7.07% | 1.50% |
| cat_recency_tau120 | $157.30 | 7.04% | 0.50% |
| baseline | $158.09 | 7.11% | 0.00% |
| cat_dollar_target | $158.47 | 7.23% | -0.24% |
| cat_enriched | $158.71 | 7.09% | -0.39% |
| cat_lgbm_log50 | $158.85 | 7.15% | -0.48% |
| cat_spline_log75 | $159.33 | 7.15% | -0.78% |
| lgbm_spline_log75 | $160.70 | 7.22% | -1.65% |
| lightgbm_l1 | $161.03 | 7.26% | -1.86% |
| lgbm_spline_log50 | $163.35 | 7.32% | -3.32% |
| robust_spline | $174.17 | 7.73% | -10.17% |

## Stability check

Fixed screen passed: **True**. It requires at least 3% mean MAE improvement, improvements in at least four months, no month more than 10% worse, and no mean MAPE increase above 0.05 percentage points.

Worst monthly relative MAE change: +3.90%. Mean MAPE change: -0.289 percentage points.

| Month | Baseline MAE | Candidate MAE |
| --- | --- | --- |
| 2025-04 | $348.15 | $315.31 |
| 2025-05 | $114.67 | $109.80 |
| 2025-06 | $133.18 | $122.04 |
| 2025-07 | $104.94 | $101.09 |
| 2025-08 | $167.55 | $174.09 |
| 2025-09 | $80.07 | $78.46 |

## Uncertainty

Paired month-stratified circular seven-day block bootstrap, 3,000 repetitions. Conventional 95% interval for dollar MAE reduction: [7.393125523961285, 8.544701732198833]. Family-adjusted interval across 11 challengers: [7.187479521621785, 8.811325495034536].

Positive reductions favour the candidate. These intervals depend on the block-bootstrap assumptions and describe variation in the observed periods. They do not establish accuracy on the hidden November-December labels or new seasons.

## Error slices

These are pooled April-September rows, rather than the macro monthly selection metric. No row is removed from the overall result.

| Slice | Model | Rows | MAE | MAPE |
| --- | --- | --- | --- | --- |
| all | baseline | 28856 | $158.20 | 7.11% |
| all | cat_equipment | 28856 | $150.20 | 6.82% |
| under_500_miles | baseline | 6181 | $68.87 | 9.05% |
| under_500_miles | cat_equipment | 6181 | $66.53 | 8.86% |
| 500_to_1499_miles | baseline | 14475 | $127.16 | 6.44% |
| 500_to_1499_miles | cat_equipment | 14475 | $121.99 | 6.18% |
| 1500_plus_miles | baseline | 8200 | $280.31 | 6.84% |
| 1500_plus_miles | cat_equipment | 8200 | $263.06 | 6.43% |
| Dry Van | baseline | 16361 | $151.76 | 6.81% |
| Dry Van | cat_equipment | 16361 | $144.70 | 6.64% |
| Flatbed | baseline | 5231 | $159.23 | 7.11% |
| Flatbed | cat_equipment | 5231 | $158.05 | 7.03% |
| Reefer | baseline | 7264 | $171.96 | 7.79% |
| Reefer | cat_equipment | 7264 | $156.93 | 7.07% |

## Matching the original evaluation windows

These comparisons were run after the monthly winner was locked. October has already been examined and is explicitly exploratory. It is not reused to change the locked winner. The original baseline results are reproduced and checked against the published metrics.

| Period | Model | MAE | MAPE | Rows |
| --- | --- | --- | --- | --- |
| June-July | baseline | $117.19 | 4.33% | 9695 |
| June-July | cat_equipment | $111.14 | 4.18% | 9695 |
| August-September | baseline | $123.32 | 5.73% | 9429 |
| August-September | cat_equipment | $126.17 | 5.79% | 9429 |
| October exploratory | baseline | $95.93 | 4.44% | 4853 |
| October exploratory | cat_equipment | $94.41 | 4.41% | 4853 |

Original two selection windows only:
| Model | Mean MAE | Mean MAPE |
| --- | --- | --- |
| baseline | $120.25 | 5.03% |
| cat_equipment | $118.66 | 4.99% |

Three reference windows, including the exploratory October comparison:
| Model | Mean MAE | Mean MAPE |
| --- | --- | --- |
| baseline | $112.15 | 4.83% |
| cat_equipment | $110.58 | 4.79% |

These are macro averages of windows, not pooled per-load scores. comparison_predictions.csv provides all 23,977 matching test rows with both models for independent recomputation.

## Deliverables and boundaries

The existing submission code, prediction files and PDF remain unchanged, with SHA-256 checks recorded in provenance.json. Separate candidate files contain 12,000 final-load predictions and 31 fixed December scenarios. Passing the official scorer checks structure and produces the chart; hidden accuracy remains unknown.

Run python follow_up/verify_research.py to independently recalculate every candidate metric, check row coverage and IDs, and verify model persistence. See verification.json and scorer_results/ after validation.

## Implementation references

LightGBM uses its documented L1 regression objective on log rate per mile: [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html). CatBoost weight experiments use its sample_weight interface: [CatBoost fit](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit). All variants and preprocessing are implemented locally in experiment.py.
