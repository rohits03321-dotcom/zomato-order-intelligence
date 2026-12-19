# Part E — Verification Log

## 1. API verification

Environment:
- Python: 3.12.10
- FastAPI: 0.168.3
- Uvicorn: 0.58.0
- ChromaDB: 1.5.9
- Scikit-learn: 1.10.0

### Startup and GET endpoints

| Endpoint | Result | HTTP status |
|---|---|---:|
| GET / | PASS | 200 |
| GET /health | PASS | 200 |
| GET /info | PASS | 200 |

Both saved models loaded successfully:
- ETA: Lasso
- Cancellation risk: LogisticRegression
- Cancellation threshold: 0.10
- Transformed feature count: 31 for each model

### Prediction parity

Five complete rows from `data/test.csv` were checked against direct offline predictions from the saved pipelines.

| Test | Result |
|---|---|
| ETA prediction parity, row 1 | PASS |
| ETA prediction parity, row 2 | PASS |
| ETA prediction parity, row 3 | PASS |
| ETA prediction parity, row 4 | PASS |
| ETA prediction parity, row 5 | PASS |
| Cancellation probability parity, all 5 rows | PASS |

Tolerance: absolute difference <= 1e-9.

### Validation and security

| Check | Expected | Actual | Result |
|---|---|---|---|
| `items = 0` | HTTP 422 | HTTP 422 | PASS |
| Prompt injection request | Refused | Refused | PASS |

Command:
`python tests/api_checks.py`

Final output:
`ALL API CHECKS PASSED`

Hugging Face emitted an unauthenticated-request warning during embedding model loading. It did not prevent successful execution.

## 2. Release gates verification

Command:
`python mlops/pipeline_gates.py`

### Normal release test

| Gate | Checks | Result |
|---|---:|---|
| Data quality | 5/5 | PASS |
| Model performance | 3/3 | PASS |
| Output validation | 2/2 | PASS |
| **Total** | **10/10** | **PASS** |

Key metrics:
- ETA test RMSE: 4.9176
- Baseline ETA RMSE: 14.7496
- Maximum allowed ETA RMSE: 10.3247
- Cancellation test PR-AUC: 0.3360
- Minimum required PR-AUC: 0.1313
- Cancellation threshold: 0.10
- Transformed feature count: 31
- Missing values after preprocessing: 0

The 5% minimum minority-class share is a configurable guardrail relaxed for this rare-event dataset, whose training cancellation share is approximately 6.54%.

### Deliberate failure test

Command:
`python mlops/pipeline_gates.py --force-failure`

| Check | Expected failure | Actual |
|---|---|---|
| Feature count | 32 instead of 31 | FAIL |
| Constant features | 1 instead of 0 | FAIL |

- Total checks: 10
- Passed: 8
- Failed: 2
- Final result: RELEASE GATE: FAILED
- Process exit code: 1

The deliberate failure test confirms that the release gate detects invalid feature structure and returns a non-zero exit code, preventing release.

## 3. Packaging verification

Files checked:
- `Dockerfile`
- `requirements.txt`
- `.dockerignore`
- `.gitignore`

Command:
`python -m pip check`

Result:
`No broken requirements found.`

Docker was not installed or available in PATH in the verification environment.
Therefore, Docker image build and container startup were not executed.
Container-level dependency resolution remains unverified.

## 4. Monitoring and structured logging verification

The API prediction logger was checked for operational metadata and privacy-conscious logging.

The 200-request monitoring simulation produced:

| Check | Result |
|---|---:|
| Prediction requests attempted | 200 |
| Successful prediction log records | 200 |
| HTTP request errors | 0 |
| ETA requests | 100 |
| Cancellation-risk requests | 100 |
| Cancellation flags in last 100 predictions | 33 |
| P50 latency | 42.474 ms |
| P95 latency | 57.855 ms |
| P99 latency | 97.436 ms |
| Raw request/customer identifiers in inspected logs | False |

Final result: PASS.

Logs contain timestamp, model version, endpoint, prediction,
confidence and latency. Raw request bodies are not logged.

## 5. Drift detection verification

Command:
`python mlops/drift.py`

Train and test distributions were compared using PSI and
Kolmogorov-Smirnov tests for numeric features.

### Normal train-test comparison

All monitored feature PSI values were below 0.01:

| Feature | PSI |
|---|---:|
| items | 0.008884 |
| order_value_inr | 0.001771 |
| distance_km | 0.002610 |
| prep_time_min | 0.002428 |
| rider_load | 0.000993 |
| promo_used | 0.000308 |
| weather | 0.000682 |

No significant distribution drift was detected in the normal comparison.

### Artificial drift test

An artificial shift was introduced to verify detection:

| Feature | Artificial PSI | Result |
|---|---:|---|
| distance_km | 4.685087 | Significant drift detected |
| weather | 0.390384 | Significant drift detected |

Both artificial shifts were detected successfully.

Final result: DRIFT DETECTION CHECKS PASSED.

The drift report is saved at `reports/partE_drift_detection.md`.

## 6. Responsible AI verification

### Privacy
- Data inventory and identifier classification documented.
- Email pattern matches: 0.
- Phone pattern matches: 0.
- Inspected prediction logs contained no raw request/customer identifiers.
- Regex scanning limitations documented.

### Fairness
City-wise cancellation-risk metrics were evaluated on the held-out test data.

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.067937 |
| Equal opportunity difference | 0.153070 |
| Selection ratio | 0.689855 |

Differences are documented for investigation. No city-specific thresholds
or automatic adverse actions were introduced.

### Human oversight
- Low, medium and high risk bands documented.
- Human review required for high-risk alerts.
- Automatic cancellation or denial based solely on model predictions prohibited.
- High-risk test band: 19 orders, including 13 actual cancellations.

### Model cards and governance
- `docs/model_card_eta.md` created.
- `docs/model_card_cancel_risk.md` created.
- `docs/responsible_ai_risk_register.md` created.
- Seven risks and five decision records documented.
- Potential target leakage from `delivery_time_min` and `refund_issued`
  remains an open production-readiness concern.

Supporting report:
`reports/partE_responsible_ai.md`

Final result: Responsible AI documentation and project-level checks completed.
Production deployment is not certified.
