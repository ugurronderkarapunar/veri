import pytest

from mlkit.inputs import parse_matrix


def test_parses_square_matrix_with_bar_rows():
    assert parse_matrix("0 1 5 | 1 0 2 | 4 1 0") == ((0.0, 1.0, 5.0), (1.0, 0.0, 2.0), (4.0, 1.0, 0.0))


def test_semicolon_and_newline_separators():
    assert parse_matrix("0;1\n1;0") == ((0.0, 1.0), (1.0, 0.0))


def test_empty_text_gives_empty_matrix():
    assert parse_matrix("") == ()
    assert parse_matrix("  |  ") == ()


def test_turkish_decimal_comma_is_one_number():
    assert parse_matrix("0 0,5 | 2 0") == ((0.0, 0.5), (2.0, 0.0))


def test_non_square_is_rejected():
    with pytest.raises(ValueError, match="kare"):
        parse_matrix("0 1 | 1 0 3")


def test_non_numeric_token_is_rejected_with_hint():
    with pytest.raises(ValueError, match="sayı okunamadı"):
        parse_matrix("0 abc | 1 0")


def test_old_comma_format_fails_loudly():
    # Eski biçim "0,1,5" artık tek bir sayı olarak okunamaz; sessizce yanlış matris üretmemeli.
    with pytest.raises(ValueError):
        parse_matrix("0,1,5; 1,0,2; 4,1,0")
