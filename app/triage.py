import json
import re

CATEGORIES = [
    "refund",
    "wrong_item",
    "payment_failure",
    "account",
    "delivery_delay",
    "food_quality",
]

RULES = {
    "payment_failure": [
        r"\bpayment\b", r"\bpaid\b", r"\bdebited\b",
        r"\bdeducted\b", r"\bcharged\b", r"\bcharge\b",
        r"\bupi\b", r"\bcard declined\b", r"\bpayment failed\b",
        r"\bdouble charge\b", r"\btwice\b",
    ],
    "refund": [
        r"\brefund\b", r"\breimbursement\b", r"\bmoney back\b",
        r"\bcancelled order\b", r"\bcanceled order\b",
        r"\breturn my money\b",
    ],
    "wrong_item": [
        r"\bwrong item\b", r"\bwrong order\b", r"\bdifferent dish\b",
        r"\bmissing item\b", r"\bitems are missing\b",
        r"\bitem is missing\b", r"\bsomeone else's food\b",
        r"\bdifferent food\b",
    ],
    "account": [
        r"\baccount\b", r"\blog ?in\b", r"\blogout\b",
        r"\botp\b", r"\bpassword\b", r"\bphone number\b",
        r"\bmobile number\b", r"\bsaved address\b",
        r"\bdelete my account\b",
    ],
    "delivery_delay": [
        r"\blate\b", r"\bdelay\b", r"\bwaiting\b",
        r"\barrived after\b", r"\bnot reached\b",
        r"\brider\b", r"\bdelivery time\b",
        r"\bnot delivered\b", r"\bsince long\b",
    ],
    "food_quality": [
        r"\btasted bad\b", r"\bsmell(ed)? off\b",
        r"\bsoggy\b", r"\bundercooked\b", r"\bcold\b",
        r"\bstale\b", r"\boily\b", r"\bpoor quality\b",
        r"\bhair in my food\b", r"\bspoiled\b",
    ],
}


def classify_ticket(text, prompt):
    """
    Deterministic ticket classifier.
    The prompt argument is retained for compatibility with the
    zero-shot and few-shot evaluation interface.
    Returns valid JSON containing exactly one category.
    """
    text = str(text).lower()
    scores = {category: 0 for category in CATEGORIES}

    for category, patterns in RULES.items():
        for pattern in patterns:
            if re.search(pattern, text):
                scores[category] += 1

    # Resolve ambiguous cases using the strongest matching category.
    # Payment failure takes priority over refund when payment signals exist.
    priority = [
        "payment_failure",
        "wrong_item",
        "food_quality",
        "account",
        "delivery_delay",
        "refund",
    ]

    best_category = max(
        priority,
        key=lambda category: scores[category]
    )

    if scores[best_category] == 0:
        best_category = "delivery_delay"

    return json.dumps({"category": best_category})
