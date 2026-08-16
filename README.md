# AAVAiL Customer Churn Prediction & Deployment

A GitHub-ready capstone project implementing an end-to-end AI workflow for AAVAiL: data ingestion, missing-value handling, EDA, model comparison, API deployment, logging, monitoring, unit tests, and Docker packaging.

> **Dataset note:** The repository includes a synthetic AAVAiL-shaped demo dataset so the project runs immediately. Replace `data/raw/aavail_customers.csv` with the course dataset using the same columns to produce results from your real assignment data.

## Rubric coverage

| Peer-review criterion | Where it is implemented |
|---|---|
| Unit tests for API | `tests/test_api.py` |
| Unit tests for model | `tests/test_model.py` |
| Unit tests for logging | `tests/test_logging.py` |
| One script runs all tests | `python run_tests.py` |
| Performance monitoring | `src/monitor.py` + prediction logs |
| Test I/O isolated from production | pytest `tmp_path` for logs; tests read model only |
| API supports a specific country and all countries | `/predict` and `/predict/all-countries` |
| Data ingestion automated | `src/data_ingestion.py` |
| Multiple models compared | baseline, logistic regression, random forest, gradient boosting |
| EDA uses visualizations | `src/eda.py`, outputs in `figures/` |
| Dockerized | `Dockerfile` |
| Baseline vs model visualization | `figures/model_comparison.png` |

## Data ingestion and missing values

`src/data_ingestion.py`:
- validates required fields;
- counts missing values before cleaning;
- removes duplicate `customer_id` observations;
- median-imputes `age` and `num_streams`;
- uses `unknown` for missing categorical values;
- creates a `churn` target as `1 - is_subscriber`;
- writes a machine-readable ingestion report.

Run:

```bash
python -m src.data_ingestion
```

## EDA and the Singapore investigation

```bash
python -m src.eda
```

Generated artifacts include:
- `missing_values_summary.png`
- `churn_by_country.png`
- `engagement_singapore_us.png`
- `subscriber_type_singapore_us.png`
- `singapore_us_summary.csv`

The investigative workflow compares Singapore with the United States on churn rate, engagement (`num_streams`) and subscriber type. In the included demo dataset, Singapore is intentionally constructed to exhibit higher churn associated with lower engagement and a larger risk contribution from the basic plan. When the real AAVAiL dataset is substituted, the same pipeline recomputes the evidence rather than hard-coding this conclusion.

## Model training and comparison

```bash
python -m src.train
```

Candidate models:
1. Dummy classifier baseline
2. Logistic Regression
3. Random Forest
4. Gradient Boosting

The best non-baseline model is selected by ROC AUC and saved to `models/final_model.joblib`. Metrics are saved in `models/metrics.json` and a comparison visualization is saved in `figures/model_comparison.png`.

## API

Start the API:

```bash
python -m src.api
```

Health check:

```bash
curl http://localhost:8080/health
```

Specific country prediction:

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"country_name":"singapore","age":35,"num_streams":12,"subscriber_type":"basic"}'
```

Compare the same customer profile across countries:

```bash
curl -X POST http://localhost:8080/predict/all-countries \
  -H "Content-Type: application/json" \
  -d '{"age":35,"num_streams":12,"subscriber_type":"basic","countries":["singapore","united_states"]}'
```

## Logging and monitoring

Every `/predict` request is logged to `logs/predictions.csv` with timestamp, country, predicted churn and probability.

```bash
python -m src.monitor
```

This produces a summary of request volume and mean predicted churn probability overall and by country. In a production extension, these values can be compared against training-time distributions and realized outcomes to trigger drift/performance alerts.

## Unit tests

Run all tests with one command:

```bash
python run_tests.py
```

The logging/API tests use pytest temporary files, which prevents unit tests from writing to production log locations.

## Docker

```bash
docker build -t aavail-churn .
docker run --rm -p 8080:8080 aavail-churn
```

The image runs data ingestion, training, and all tests at build time, then launches the API on port 8080.

## Recommended AAVAiL next steps

After running this workflow on the real AAVAiL data:
- confirm whether Singapore's elevated churn remains statistically and operationally meaningful;
- prioritize the subscriber types and engagement segments with the largest churn gap;
- test retention actions for low-engagement Singapore customers;
- monitor country-level prediction distributions and realized churn over time;
- retrain only after detecting material data or performance drift.
