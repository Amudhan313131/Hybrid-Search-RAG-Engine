"""Turn raw text into index terms.

Documents and queries must go through the same function. If they do not, a query
term can never match the document term it was meant to match.
"""

import html
import re
import unicodedata

import Stemmer

_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_APOSTROPHE = re.compile(r"['\u2019]")
# Decimals stay whole ("5.5" is a size, not a 5 and a 5); otherwise runs of letters/digits.
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")


_STEMMER = Stemmer.Stemmer("english")

# Lucene's default English list. The words carry almost no meaning in a search.
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split()
)


def tokenize(text: str, stem: bool = False) -> list[str]:
    """Split text into terms. With `stem`, also cut endings: "shoes" becomes "shoe"."""
    if "<" in text:
        text = _TAG.sub(" ", text)
    if "&" in text:
        text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _APOSTROPHE.sub("", text)
    tokens = _TOKEN.findall(text)
    return _STEMMER.stemWords(tokens) if stem else tokens
