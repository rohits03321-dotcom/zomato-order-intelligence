# Part E — Responsible AI Audit

## 1. Privacy Audit

### 1.1 Data inventory

The project uses synthetic datasets containing order, customer, restaurant,
interaction, support-ticket and model-evaluation records.

The inspected data files include:
- orders.csv
- customers.csv
- restaurants.csv
- interactions.csv
- tickets.csv
- train.csv and test.csv
- train_imputed.csv and test_imputed.csv
- train_merged.csv
- anomaly_truth.csv
- golden_set.json
- help_center.json
- oos_questions.json

### 1.2 Identifier classification

| Field examples | Classification | Handling |
|---|---|---|
| customer_id, user_id | Pseudonymous customer identifiers | Restrict access; exclude from user-facing outputs |
| order_id, ticket_id | Record identifiers | Use only where operationally required |
| restaurant_id | Business/entity identifier | Avoid unnecessary exposure |
| city, order_ts | Quasi-identifiers | Avoid publishing granular combinations |
| Monthly orders, order value, promo share, late-night share | Behavioural/transaction attributes | Aggregate where possible |
| Weather, items, payment mode, ratings | Operational attributes | Use only for the documented project purpose |

These identifiers do not directly reveal a person's name or contact details,
but combinations of records and attributes may still enable linkage.
Therefore, the datasets should not be treated as fully anonymous.

### 1.3 Free-text privacy scan

A pattern-based scan was performed on:
- golden_set.json
- help_center.json
- oos_questions.json
- tickets.csv

| Check | Matches |
|---|---:|
| Email patterns | 0 |
| Phone-number patterns | 0 |

The scan completed successfully with zero detected matches.

Limitation: pattern matching cannot guarantee that all personal information
has been removed. It may miss unusual formats, indirect identifiers,
addresses, names or other sensitive content.

### 1.4 Logging privacy

The 200-request monitoring test verified that raw request/customer identifiers
were not present in the prediction logs.

Logs retain operational fields such as timestamp, model version, endpoint,
prediction, confidence and latency. Raw request bodies are not logged.

### 1.5 Privacy safeguards

- Use synthetic data for this educational project.
- Do not expose customer-level identifiers in reports or API responses.
- Avoid logging raw request bodies or free-text support messages.
- Restrict access to datasets and model artifacts.
- Sanitize free-text content before displaying it.
- Re-run privacy checks when new datasets or text sources are introduced.

This audit is a project-level check, not a legal compliance certification
or a guarantee of anonymity.

## 2. Fairness Audit

### 2.1 Evaluation approach

The saved cancellation-risk pipeline and its selected threshold of 0.10
were used to generate predictions on the held-out test dataset.

Results were grouped by city. A positive prediction means an order is
flagged for cancellation-risk review; it does not mean the order is cancelled.

### 2.2 City-wise results

| City | Orders | Actual cancellations | Flagged orders | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 0.187259 | 0.575758 | 0.160825 | 0.195876 |
| Delhi | 450 | 25 | 68 | 0.151111 | 0.560000 | 0.127059 | 0.205882 |
| Hyderabad | 426 | 29 | 76 | 0.178404 | 0.689655 | 0.141058 | 0.263158 |
| Mumbai | 525 | 29 | 115 | 0.219048 | 0.655172 | 0.193548 | 0.165217 |
| Pune | 473 | 41 | 78 | 0.164905 | 0.536585 | 0.129630 | 0.282051 |

### 2.3 Group fairness metrics

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.067937 |
| Equal opportunity difference | 0.153070 |
| Selection ratio | 0.689855 |

The selection rate is highest in Mumbai and lowest in Delhi.
The true-positive rate is highest in Hyderabad and lowest in Pune.

These differences warrant investigation. They do not, by themselves,
prove discrimination or establish its cause.

### 2.4 Fairness limitations and safeguards

- City is the only grouping attribute evaluated in this audit.
- Group sizes and cancellation counts differ.
- Small group samples can make rates unstable.
- No separate city-specific prediction thresholds were introduced.
- Fairness metrics should be monitored alongside model quality and
  operational outcomes.
- A flagged prediction must lead to human review, not automatic
  cancellation or denial of service.

Detailed results are saved in `reports/partE_fairness_by_city.csv`
and `reports/partE_fairness_audit.md`.

## 3. Human Oversight Policy

### 3.1 Risk band evaluation

The saved cancellation-risk model was evaluated on 2,392 held-out test
orders using its predicted probabilities.

The selected cost-optimized threshold is 0.10. A probability of 0.50
is used as a comparison boundary based on the default classification
threshold; it is not a separately optimized threshold.

| Risk band | Probability | Orders | Actual cancellations | Non-cancellations | Observed cancellation rate |
|---|---|---:|---:|---:|---:|
| Low | Below 0.10 | 1,958 | 63 | 1,895 | 3.22% |
| Medium | 0.10 to below 0.50 | 415 | 81 | 334 | 19.52% |
| High | 0.50 or above | 19 | 13 | 6 | 68.42% |
| Total | All probabilities | 2,392 | 157 | 2,235 | 6.56% |

### 3.2 Required human actions

**Low risk (< 0.10)**
- Continue normal order processing and standard monitoring.
- Do not assume that cancellation is impossible.
- Keep normal customer support available.

**Medium risk (0.10 to < 0.50)**
- Consider a soft order-status confirmation when operationally appropriate.
- A support agent may review additional order context if warning signals appear.
- Do not penalize or restrict a customer based only on the model score.

**High risk (>= 0.50)**
- Prioritize the order for human support review.
- Verify operational details and contact the customer when appropriate.
- The reviewer must consider real-world context before taking action.
- Never automatically cancel an order, deny service or issue a refund based only on this prediction.

### 3.3 Cost and operational rationale

The cancellation model uses the following business cost assumptions:
- False Negative (missed cancellation): INR 120.
- False Positive (unnecessary risk flag): INR 15.

A false negative is therefore assumed to cost eight times as much as a
false positive. The selected threshold of 0.10 reflects this cost-sensitive
trade-off and improves cancellation detection recall compared with the
default 0.50 threshold.

The high-risk group contains only 19 test orders. Its observed cancellation
rate is based on a small sample and should not be treated as a precise
estimate of future performance.

The risk bands are triage guidance, not guarantees of cancellation.
Human reviewers remain responsible for decisions.

### 3.4 Human oversight safeguards

- Model predictions are advisory and must not be the sole basis for adverse action.
- Customers must retain access to normal support and order services.
- Reviewers should be able to override a model recommendation.
- Review outcomes and false alerts should be monitored.
- Risk bands and operational actions should be reviewed when model performance or business costs change.

## 4. Model Cards, Risk Register and Decision Records

### 4.1 Model Cards

The following model cards document the intended use, evaluation,
limitations, monitoring requirements and responsible use of each model:

- `docs/model_card_eta.md` — ETA regression model.
- `docs/model_card_cancel_risk.md` — Cancellation-risk model.

The cancellation model card highlights the potential target leakage
risk from `delivery_time_min` and `refund_issued`. Their availability
at the intended prediction time must be verified before production use.

### 4.2 Risk Register

The project risk register is maintained in
`docs/responsible_ai_risk_register.md`.

It records seven project risks, their qualitative likelihood and impact,
mitigations and current status. Key open risks include synthetic-data
limitations and potential target leakage.

### 4.3 Decision Records

Five decision records document important project choices:

- DR-001: Cost-sensitive cancellation threshold.
- DR-002: Human oversight for cancellation-risk predictions.
- DR-003: Privacy-conscious prediction logging.
- DR-004: Feature availability review before production.
- DR-005: Drift monitoring before retraining.

### 4.4 Supporting Audit Evidence

- `reports/partE_fairness_by_city.csv` — City-wise fairness metrics.
- `reports/partE_fairness_audit.md` — Detailed fairness analysis.
- `reports/partE_drift_detection.md` — Drift detection methodology and results.

These documents support responsible review but do not establish
production readiness or legal compliance.
