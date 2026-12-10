import math

import pytest

from mlkit.parsing import parse_number


@pytest.mark.parametrize("value, locale, expected", [
    ("1.234", "tr", 1234.0),
    ("1.234,56", "tr", 1234.56),
    ("12,5", "tr", 12.5),
    ("%15", "tr", 15.0),
    ("₺1.200", "tr", 1200.0),
    ("1.234.567,89", "tr", 1234567.89),
    ("1,234.5", "en", 1234.5),
    ("1,234", "en", 1234.0),
    ("3.5", "en", 3.5),
    (7, "tr", 7.0),
])
def test_parse_number_locale(value, locale, expected):
    assert parse_number(value, locale) == pytest.approx(expected)


@pytest.mark.parametrize("value", ["abc", "", None, float("nan"), True])
def test_parse_number_invalid_returns_nan(value):
    assert math.isnan(parse_number(value, "tr"))


def test_invalid_locale_raises():
    with pytest.raises(ValueError):
        parse_number("1", "de")
