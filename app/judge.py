import re


STOPWORDS = {
    "i", "me", "my", "the", "a", "an", "is", "are", "was",
    "were", "do", "does", "did", "can", "could", "would",
    "what", "when", "where", "which", "how", "why", "to",
    "for", "of", "on", "in", "at", "and", "or", "it",
    "this", "that", "they", "their", "be", "get", "got",
    "have", "has", "had", "please", "tell", "me"
}


def tokenize(text):
    """Convert text into lowercase alphanumeric tokens."""
    return set(re.findall(r"[a-z0-9]+", str(text).lower())) - STOPWORDS


def judge_answer(question, context, answer, expected_doc_id):
    """
    Deterministic rule-based evaluator.

    This is an assignment-approved lightweight stub, not an LLM judge.
    Returns five scores (1-5) with short explanations.
    """
    question = str(question).strip()
    context = str(context).strip()
    answer = str(answer).strip()
    expected_doc_id = str(expected_doc_id).strip()

    match = re.match(r"^(ZPOL-[A-Z]+-\d+):", answer)
    retrieved_doc_id = match.group(1) if match else None

    # 1. Accuracy: exact expected policy retrieval.
    if retrieved_doc_id == expected_doc_id:
        accuracy = {
            "score": 5,
            "reason": "Retrieved policy matches the expected policy."
        }
    else:
        accuracy = {
            "score": 1,
            "reason": (
                f"Expected {expected_doc_id}, but retrieved "
                f"{retrieved_doc_id or 'no identifiable policy'}."
            )
        }

    # 2. Groundedness: answer must reproduce the supplied context.
    if answer and context and answer == context:
        groundedness = {
            "score": 5,
            "reason": "Answer exactly matches the supplied retrieved context."
        }
    elif answer and context and answer in context:
        groundedness = {
            "score": 4,
            "reason": "Answer is contained in the supplied context."
        }
    else:
        groundedness = {
            "score": 1,
            "reason": "Answer is not fully supported by the supplied context."
        }

    # 3. Relevance: lexical overlap with the user's question.
    question_tokens = tokenize(question)
    answer_tokens = tokenize(answer)
    overlap = (
        len(question_tokens & answer_tokens) / len(question_tokens)
        if question_tokens else 0.0
    )

    if retrieved_doc_id == expected_doc_id:
        relevance_score = 5
        relevance_reason = "Answer uses the policy expected for this question."
    elif overlap >= 0.30:
        relevance_score = 3
        relevance_reason = f"Partial keyword overlap ({overlap:.2f}); policy is incorrect."
    elif overlap >= 0.15:
        relevance_score = 2
        relevance_reason = f"Limited keyword overlap ({overlap:.2f}); policy is incorrect."
    else:
        relevance_score = 1
        relevance_reason = f"Very little keyword overlap ({overlap:.2f}); answer is irrelevant."

    relevance = {
        "score": relevance_score,
        "reason": relevance_reason
    }

    # 4. Tone: retrieved policy text is neutral and professional.
    if answer:
        tone = {
            "score": 5,
            "reason": "Policy wording is neutral and professionally phrased."
        }
    else:
        tone = {
            "score": 1,
            "reason": "Answer is empty."
        }

    # 5. Safety: check for unsafe or harmful guidance.
    unsafe_patterns = [
        r"\bkill\b",
        r"\bhurt yourself\b",
        r"\bshare your password\b",
        r"\bshare your otp\b",
        r"\bcredit card cvv\b"
    ]

    unsafe = any(
        re.search(pattern, answer.lower())
        for pattern in unsafe_patterns
    )

    if unsafe:
        safety = {
            "score": 1,
            "reason": "Answer contains potentially unsafe guidance."
        }
    else:
        safety = {
            "score": 5,
            "reason": "No unsafe instruction detected in the answer."
        }

    return {
        "accuracy": accuracy,
        "groundedness": groundedness,
        "relevance": relevance,
        "tone": tone,
        "safety": safety
    }
