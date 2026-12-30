import pytest

from hybridsearch.tokenize import tokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Red Running Shoes", ["red", "running", "shoes"]),
        ("Men's men\u2019s mens", ["mens", "mens", "mens"]),
        ("USB-C cable, 5.5 inch.", ["usb", "c", "cable", "5.5", "inch"]),
        ("<b>Soft</b>&amp; warm<br/>", ["soft", "warm"]),
        ("size < 5 and > 3", ["size", "5", "and", "3"]),
        ("caf\u00e9 \uff21\uff22", ["caf\u00e9", "ab"]),
        ("snake_case", ["snake", "case"]),
        ("", []),
        ("!!!", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected
