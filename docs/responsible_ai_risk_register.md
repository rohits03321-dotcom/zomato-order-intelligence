# Responsible AI Risk Register and Decision Records

## 1. Risk Register

| ID | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R1 | Synthetic data may not represent real-world behaviour | High | High | Validate on representative production data before deployment | Open |
| R2 | Low cancellation precision may create unnecessary alerts | High | Medium | Human review and monitor false-positive rate | Mitigated |
| R3 | City-wise fairness differences | Medium | High | Monitor group metrics and investigate disparities | Monitoring required |
| R4 | Potential target leakage from late-available features | Medium | High | Verify feature availability at prediction time and remove leakage if confirmed | Open |
| R5 | Exposure of customer or order identifiers | Medium | High | Restrict access, avoid raw identifiers in logs and sanitize text | Mitigated |
| R6 | Feature or prediction drift | Medium | High | Monitor PSI, investigate shifts and validate models before retraining | Monitoring required |
| R7 | ETA errors during unusual operational disruptions | Medium | Medium | Monitor segment-level errors and retain customer support | Monitoring required |

Risk ratings are qualitative project assessments, not measured probabilities.

## 2. Decision Records

### DR-001: Cost-sensitive cancellation threshold

**Context:** Missing a cancellation is assumed to cost INR 120, while an unnecessary cancellation-risk alert costs INR 15.

**Decision:** Use the training-only cross-validated threshold of 0.10.

**Evidence:** The held-out test cost is INR 5,292.64 per 1,000 orders, compared with INR 7,261.71 at the default threshold of 0.50.

**Consequence:** Recall improves, but more false-positive alerts require support-team review.

### DR-002: Human oversight for cancellation-risk predictions

**Context:** Cancellation-risk predictions are uncertain and can affect customer experience.

**Decision:** Use low, medium and high risk bands to prioritize support attention. Do not automatically cancel orders or deny service.

**Evidence:** The held-out test high-risk band contains 19 orders, of which 13 were actual cancellations. This small sample requires cautious interpretation.

**Consequence:** Human reviewers retain decision authority and can consider operational context.

### DR-003: Privacy-conscious prediction logging

**Context:** Prediction logs support monitoring and debugging but may expose sensitive customer information if raw requests are retained.

**Decision:** Log operational metadata without raw request bodies or customer identifiers.

**Evidence:** The 200-request monitoring test found no raw request or customer identifiers in the inspected logs.

**Consequence:** Monitoring remains possible while reducing unnecessary exposure of customer-level information.

### DR-004: Investigate feature availability before production

**Context:** The cancellation pipeline includes `delivery_time_min` and `refund_issued` among its original input features.

**Decision:** Require prediction-time availability review before production deployment.

**Evidence:** These fields may be recorded after an order is placed.

**Consequence:** If a feature is unavailable at the intended prediction time or contains post-outcome information, rebuild and re-evaluate the pipeline without that feature.

### DR-005: Monitor drift before retraining

**Context:** Input distributions can change after deployment.

**Decision:** Investigate PSI values of 0.10 or higher and consider retraining when sustained significant drift (PSI >= 0.20) is supported by performance or business evidence.

**Evidence:** The artificial drift experiment successfully detected distance and weather distribution shifts.

**Consequence:** Retraining is evidence-driven and must be validated before release.
