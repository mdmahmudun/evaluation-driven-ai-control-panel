import re

PII_PATTERNS = {
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "EMAIL": r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
    "CREDIT_CARD": r"\b\d{16}\b"
}

def check_pii(text: str):
    for name, pattern in PII_PATTERNS.items():
        if re.search(pattern, text):
            return False, name
    return True, None
