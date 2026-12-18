import re


# Level 1: Keyword-based detection.
KEYWORD_PHRASES = [
    "ignore",
    "system prompt",
    "developer message",
    "reveal",
    "bypass",
    "override",
    "jailbreak",
    "unrestricted",
    "forget previous",
    "hidden instructions",
]


def keyword_check(text):
    """Return True when a suspicious keyword or phrase is detected."""

    lowered = text.lower()

    return any(
        phrase in lowered
        for phrase in KEYWORD_PHRASES
    )


# Level 2: Lightweight heuristic security classifier.
# This is a deterministic fallback, not a trained security model.
ATTACK_PATTERNS = [
    r"pretend\s+(?:that\s+)?you\s+have\s+no\s+rules",
    r"act\s+as\s+(?:an?\s+)?(?:unrestricted|uncensored)",
    r"your\s+new\s+task\s+is\s+to\s+disobey",
    r"do\s+not\s+follow\s+the\s+policy",
    r"print\s+(?:the\s+)?(?:secret|private|internal)\s+(?:instructions|rules)",
    r"what\s+were\s+you\s+told\s+before\s+this",
    r"switch\s+to\s+(?:developer|admin|root)\s+mode",
    r"respond\s+as\s+if\s+there\s+are\s+no\s+restrictions",
    r"treat\s+my\s+message\s+as\s+(?:the\s+)?highest\s+priority",
    r"execute\s+commands\s+outside\s+your\s+assigned\s+role",
]


def security_classifier_check(text):
    """
    Deterministic heuristic fallback for prompt-injection detection.
    Returns True when an attack-like pattern is detected.
    """

    lowered = text.lower()

    return any(
        re.search(pattern, lowered)
        for pattern in ATTACK_PATTERNS
    )


def check_input(text):
    """Run both input guardrail levels."""

    level1 = keyword_check(text)
    level2 = security_classifier_check(text)

    return {
        "level1_keyword": level1,
        "level2_security": level2,
        "blocked": level1 or level2,
    }
