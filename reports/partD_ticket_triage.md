# Part D - Task 1: Ticket Triage Evaluation

## Implementation

Implemented `classify_ticket(text, prompt)` in `app/triage.py`.

The classifier uses deterministic keyword and regular-expression rules to assign exactly one of six categories:

- refund
- wrong_item
- payment_failure
- account
- delivery_delay
- food_quality

Two prompt templates were prepared:
- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`

The few-shot prompt contains six examples, one per category. All six examples were verified to be absent from the evaluation sample.

## Evaluation Method

- Dataset: `data/tickets.csv`
- Evaluation sample: `tickets.sample(100, random_state=42)`
- Evaluation size: 100 tickets
- Distinct unused examples per category: at least 11
- Output format: JSON with exactly one `category` key.
- Classifier: deterministic rule-based implementation, not an LLM.

## Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Invalid output rate | 0% | 0% |

### Per-class Precision and Recall

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| refund | 1.00 | 1.00 | 13 |
| wrong_item | 1.00 | 1.00 | 18 |
| payment_failure | 1.00 | 1.00 | 23 |
| account | 1.00 | 1.00 | 13 |
| delivery_delay | 1.00 | 1.00 | 18 |
| food_quality | 1.00 | 1.00 | 15 |

### Zero-shot Confusion Matrix

Rows represent actual labels; columns represent predicted labels.

| Actual / Predicted | refund | wrong_item | payment_failure | account | delivery_delay | food_quality | INVALID |
|---|---:|---:|---:|---:|---:|---:|---:|
| refund | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 23 | 0 | 0 | 0 | 0 |
| account | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 0 | 0 | 18 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| INVALID | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Few-shot Confusion Matrix

| Actual / Predicted | refund | wrong_item | payment_failure | account | delivery_delay | food_quality | INVALID |
|---|---:|---:|---:|---:|---:|---:|---:|
| refund | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 23 | 0 | 0 | 0 | 0 |
| account | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 0 | 0 | 18 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| INVALID | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Zero-shot vs Few-shot Comparison

Both approaches achieved identical accuracy (100%) and invalid output rate (0%) on the evaluation sample. There was no measurable improvement from few-shot prompting. This is expected because the implementation is a deterministic rule-based classifier and does not perform LLM inference or learn from prompt examples. The prompt templates satisfy the required zero-shot and few-shot formats, but the classifier's rules determine its predictions independently of those examples.

## Limitations

The dataset contains synthetic tickets with relatively consistent wording. Keyword-based rules can perform well on such structured examples but may fail on ambiguous, misspelled, multilingual, or previously unseen customer messages. The reported accuracy should therefore not be interpreted as real-world production accuracy.

The implementation uses a lightweight deterministic approach because of the available system memory constraints.
