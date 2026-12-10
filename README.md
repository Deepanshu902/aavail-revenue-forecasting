# AAVAIL revenue forecasting
Maintainer: Deepanshu. AI-assisted implementation; dataset and assignment guidance from [IBM AAVAIL capstone](https://github.com/aavail/ai-workflow-capstone).

Forecast total revenue for the 30 days beginning on a supplied date, for a country or all countries. The historical data is bundled in `data/official.zip` (original course archive).

## Run
```bash
pip install -r requirements.txt
python prepare.py
python monitor.py
python run_tests.py
python app.py
```
The prepared daily tables and model artifacts are already included. `prepare.py` regenerates them.

```bash
curl -X POST http://localhost:8080/predict -H 'Content-Type: application/json' -d '{"country":"United Kingdom","date":"2019-08-01"}'
curl -X POST http://localhost:8080/predict -H 'Content-Type: application/json' -d '{"country":"all","date":"2019-08-01"}'
curl -X POST http://localhost:8080/train
curl http://localhost:8080/logfile
```
Dates must have 90 days of historical data and cannot extend beyond the day after the latest training observation.

## Docker
```bash
docker build -t aavail-forecast .
docker run --rm -p 8080:8080 aavail-forecast
```
Docker and Flask HTTP tests were not executable in the generation environment. Four core tests passed and one HTTP test was skipped. See `reports/tests.txt`. Run the full suite after installing requirements. This is a local demonstration, not a hardened public API.

## Findings
See [summary report](reports/summary.md), [metrics](reports/metrics.csv), [production monitoring](reports/production_monitor.csv) and the charts below.

![Revenue](reports/revenue.png)
![Countries](reports/countries.png)
![Comparison](reports/comparison.png)
