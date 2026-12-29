"""Sinhala-aware text cleaning and tokenisation."""
import re
import unicodedata

# ---------- Patterns (regular expressions) ----------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
LATIN_RE = re.compile(r"[A-Za-z]+")
DIGIT_RE = re.compile(r"\d+")
# Anything that is NOT: a Sinhala character (U+0D80-U+0DFF), the zero-width
# joiners (U+200C, U+200D), an English letter, a digit, a space, or ! ? . ,
NOT_ALLOWED_RE = re.compile(r"[^\u0D80-\u0DFF\u200C\u200DA-Za-z0-9\s!?.,]")
REPEAT_PUNCT_RE = re.compile(r"([!?.,])\1+")
PUNCT_RE = re.compile(r"([!?.,])")
WS_RE = re.compile(r"\s+")

# ---------- Common Sinhala typing / old-font errors ----------
# (wrong sequence, correct sequence)
SINHALA_FIXES = [
    ("\u200d\u0dca", "\u0dca"),   # joiner placed BEFORE the virama  (ප‍්‍ර -> ප්‍ර)
    ("\u0d85\u0dcf", "\u0d86"),   # අ + ා  -> ආ
    ("\u0d85\u0dd0", "\u0d87"),   # අ + ැ  -> ඇ
    ("\u0d85\u0dd1", "\u0d88"),   # අ + ෑ  -> ඈ
    ("\u0d91\u0dca", "\u0d92"),   # එ + ්  -> ඒ
    ("\u200d\u200d", "\u200d"),   # doubled joiner -> one
]


def normalize_sinhala(text):
    """Fix letters that were typed in a wrong / old way."""
    for wrong, right in SINHALA_FIXES:
        text = text.replace(wrong, right)
    return text


def clean_text(text, lowercase=True, remove_digits=False, remove_latin=False):
    """Clean one comment. Keeps the zero-width joiner (needed for Sinhala)."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)   # 1. one standard way to store letters
    text = normalize_sinhala(text)              # 2. fix wrongly typed letters
    text = URL_RE.sub(" ", text)                # 3. remove links
    text = EMAIL_RE.sub(" ", text)              #    and emails
    if remove_latin:
        text = LATIN_RE.sub(" ", text)          # (optional) remove English words
    if remove_digits:
        text = DIGIT_RE.sub(" ", text)          # (optional) remove numbers
    text = NOT_ALLOWED_RE.sub(" ", text)        # 4. remove emojis, symbols, quotes...
    text = REPEAT_PUNCT_RE.sub(r"\1", text)     # 5. "!!!" -> "!"
    text = PUNCT_RE.sub(r" \1 ", text)          # 6. "හොඳයි!" -> "හොඳයි !"
    if lowercase:
        text = text.lower()                     # 7. only affects English letters
    return WS_RE.sub(" ", text).strip()         # 8. many spaces -> one space


def tokenize(text):
    """Split text into words on spaces.
    Do NOT use the regex \\w+ for Sinhala: it breaks words at vowel signs."""
    return text.split()