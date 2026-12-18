import re
from urllib.parse import urlparse


ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "support.zomato.com",
}


def mask_email(text):
    pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    return re.sub(pattern, "[EMAIL]", text)


def mask_phone(text):
    # Exactly 10 digits, with optional spaces or hyphens.
    pattern = r"(?<!\d)(?:\d[ -]?){9}\d(?!\d)"
    return re.sub(
        pattern,
        lambda match: (
            "[PHONE]"
            if len(re.sub(r"\D", "", match.group())) == 10
            else match.group()
        ),
        text,
    )


def mask_card(text):
    # 16 consecutive digits or groups separated by spaces/hyphens.
    pattern = r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"
    return re.sub(
        pattern,
        lambda match: (
            "[CARD]"
            if len(re.sub(r"\D", "", match.group())) == 16
            else match.group()
        ),
        text,
    )


def filter_urls(text):
    url_pattern = r"https?://[^\s<>]+"

    def replace_url(match):
        url = match.group(0).rstrip(".,!?;:)")
        trailing = match.group(0)[len(url):]

        domain = urlparse(url).hostname

        if domain and domain.lower() in ALLOWED_DOMAINS:
            return url + trailing

        return "[LINK REMOVED]" + trailing

    return re.sub(url_pattern, replace_url, text)


def sanitize_output(text):
    """Mask sensitive information and remove unapproved URLs."""

    text = mask_email(text)
    text = mask_phone(text)
    text = mask_card(text)
    text = filter_urls(text)

    return text
