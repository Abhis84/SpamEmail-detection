import re

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+")
MONEY_RE = re.compile(r"[$€£]\s*\d+(?:[.,]\d+)?")
NUMBER_RE = re.compile(r"\d+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
WHITESPACE_RE = re.compile(r"\s+")

PHISHING_PATTERNS = [
    ("bank", re.compile(r"\bbank\b", re.IGNORECASE)),
    ("password", re.compile(r"\bpasswords?\b", re.IGNORECASE)),
    ("otp", re.compile(r"\botp\b", re.IGNORECASE)),
    ("click", re.compile(r"\bclick\b", re.IGNORECASE)),
    ("verify", re.compile(r"\bverif(?:y|ied|ication)\b", re.IGNORECASE)),
    ("urgent", re.compile(r"\burgent(?:ly)?\b", re.IGNORECASE)),
    ("winner", re.compile(r"\bwinner\b", re.IGNORECASE)),
    ("prize", re.compile(r"\bprize\b", re.IGNORECASE)),
    ("credit card", re.compile(r"\bcredit\s+card\b", re.IGNORECASE)),
    ("account suspended", re.compile(r"\baccount\s+suspended\b", re.IGNORECASE)),
    ("suspended", re.compile(r"\bsuspended\b", re.IGNORECASE)),
    ("confirm", re.compile(r"\bconfirm\b", re.IGNORECASE)),
    ("login/sign in", re.compile(r"\b(?:log\s*in|sign\s*in)\b", re.IGNORECASE)),
    ("wire transfer", re.compile(r"\bwire\s+transfer\b", re.IGNORECASE)),
    ("locked", re.compile(r"\blocked\b", re.IGNORECASE)),
    ("expire", re.compile(r"\bexpir(?:e|ed|ing|es)\b", re.IGNORECASE)),
]

IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
SHORTENER_URL_RE = re.compile(
    r"https?://(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|rb\.gy|is\.gd|cutt\.ly)/\S+",
    re.IGNORECASE,
)
AT_IN_URL_RE = re.compile(r"https?://[^/\s]*@", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalize text while preserving spam/phishing signal tokens."""
    normalized = ZERO_WIDTH_RE.sub("", str(text)).lower()
    normalized = URL_RE.sub(" urltoken ", normalized)
    normalized = EMAIL_RE.sub(" emailtoken ", normalized)
    normalized = MONEY_RE.sub(" moneytoken ", normalized)
    normalized = NUMBER_RE.sub(" numtoken ", normalized)
    normalized = NON_ALNUM_RE.sub(" ", normalized)
    normalized = WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def analyze_phishing(text: str) -> tuple[bool, list[str]]:
    """Detect phishing keywords (whole-word) and suspicious URL patterns."""
    cleaned_raw = ZERO_WIDTH_RE.sub("", str(text))
    reasons: list[str] = []

    for label, pattern in PHISHING_PATTERNS:
        if pattern.search(cleaned_raw):
            reasons.append(label)

    if IP_URL_RE.search(cleaned_raw):
        reasons.append("IP-based URL")
    if SHORTENER_URL_RE.search(cleaned_raw):
        reasons.append("shortened URL")
    if AT_IN_URL_RE.search(cleaned_raw):
        reasons.append("obfuscated '@' in URL")

    return bool(reasons), reasons
