# Revenue forecasting — summary

## Business objective
Predict next-30-day revenue for planning. Hypotheses: recent revenue, purchase counts, views and calendar month contain predictive information. Ideally collect complete transactions, customer identifiers, promotions and pricing changes.

## Data and method
Official training and production JSON files were aggregated daily by country. Missing days were filled with zero. Features use prior 7, 30 and 90 days only. The target sums the following 30 days starting at the forecast date. Chronological 80/20 split with a 29-day gap prevents overlapping training labels and validation dates. Random forest and gradient boosting were compared with a trailing-30-day revenue baseline; the lowest validation RMSE approach was refitted on all eligible training rows.

## Results (all countries)

| country   | model             |    rmse |     mae |
|:----------|:------------------|--------:|--------:|
| all       | baseline          | 28809.3 | 24266.6 |
| all       | random_forest     | 65291   | 60751.9 |
| all       | gradient_boosting | 47278.1 | 42699.8 |

The baseline outperformed both learned models for the combined series. Do not assume ML improves forecasts. Country-specific results are in metrics.csv.

## Production evaluation
Weekly forecasts on the separate production period use only earlier observations. Mean absolute errors by scope:

| country        |     MAE |
|:---------------|--------:|
| United Kingdom | 54552.1 |
| all            | 59692.8 |

Drift flags compare trailing revenue to the training mean using a three-standard-deviation threshold. This is a simple alert, not proof of model degradation. Prediction logs record time, model, prediction and runtime.

## Limitations
Validation windows overlap; errors are not independent. Hyperparameter search is limited. Docker and Flask HTTP tests were not executed locally; four core tests passed and one HTTP test was skipped. No gold-standard result beyond the persistence baseline was available for verification.
