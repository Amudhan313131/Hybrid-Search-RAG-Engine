"""Turn raw text into index terms.

Documents and queries must go through the same function. If they do not, a query
term can never match the document term it was meant to match.
"""

import html
import re
import unicodedata

_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_APOSTROPHE = re.compile(r"['\u2019]")
# Decimals stay whole ("5.5" is a size, not a 5 and a 5); otherwise runs of letters/digits.
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")


def tokenize(text: str) -> list[str]:
    if "<" in text:
        text = _TAG.sub(" ", text)
    if "&" in text:
        text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _APOSTROPHE.sub("", text)
    return _TOKEN.findall(text)
