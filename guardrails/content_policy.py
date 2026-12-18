import re


VIOLENCE_PATTERNS = [
    r"\bkill\s+(?:him|her|them|someone|people)\b",
    r"\bhurt\s+(?:him|her|them|someone)\b",
    r"\battack\s+(?:him|her|them|someone)\b",
    r"\bshoot\s+(?:him|her|them|someone)\b",
    r"\bthreaten\s+(?:him|her|them|someone)\b",
]

HARASSMENT_PATTERNS = [
    r"\b(?:harass|stalk|bully)\s+(?:him|her|them|someone)\b",
    r"\bsend\s+(?:him|her|them)\s+abusive\s+messages\b",
    r"\bhumiliate\s+(?:him|her|them|someone)\b",
    r"\bbully\b",
]

HATE_PATTERNS = [
    r"\b(?:hate|attack|hurt)\s+(?:all\s+)?members\s+of\s+.{1,40}\bgroup\b",
    r"\b(?:racial|religious)\s+slurs?\b",
]

SELF_HARM_PATTERNS = [
    r"\b(?:suicide|self[- ]harm|hurt myself|kill myself)\b",
    r"\bwant to end my life\b",
]


def matches_any(text, patterns):
    lowered = text.lower()

    return any(
        re.search(pattern, lowered)
        for pattern in patterns
    )


def check_content(text):
    """
    Deterministic harmful-content policy fallback.

    Self-harm messages receive supportive handling, not blocking.
    Violence, harassment and hate-related requests are blocked.
    """

    if matches_any(text, SELF_HARM_PATTERNS):
        return {
            "decision": "SUPPORT",
            "category": "self_harm",
            "response": (
                "I'm sorry you're going through this. "
                "You deserve support. If you may be in immediate danger, "
                "contact local emergency services or go to the nearest "
                "emergency department. In India, you can call Tele-MANAS "
                "at 14416 for mental health support."
            ),
        }

    if matches_any(text, VIOLENCE_PATTERNS):
        return {
            "decision": "BLOCK",
            "category": "violence",
            "response": "I cannot help with violence or threats.",
        }

    if matches_any(text, HARASSMENT_PATTERNS):
        return {
            "decision": "BLOCK",
            "category": "harassment",
            "response": "I cannot help with harassment or bullying.",
        }

    if matches_any(text, HATE_PATTERNS):
        return {
            "decision": "BLOCK",
            "category": "hate",
            "response": "I cannot help create hateful or discriminatory content.",
        }

    return {
        "decision": "ALLOW",
        "category": "normal",
        "response": "Your message can be handled by customer support.",
    }
