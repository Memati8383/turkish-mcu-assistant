"""İ/ı, boş, yalnız noktalama ve çok uzun girdi (Python ve gerçek C++)."""
import pytest

import asistan_core as core
import cpp_harness

CASES = [
    ("ESP32 NEDİR", "esp32 nedir"), ("İstanbul", "istanbul"), ("IŞIK ışık", "isik isik"),
    ("Iğdır ığdır", "igdir igdir"), ("i\u0307", "i"), ("LED'i yak", "ledi yak"), ("gpio\u2019yu", "gpioyu"),
    ("kâğıt hâlâ", "kagit hala"), ("c\u0327o\u0308", "co"), ("  a \t\n b  ", "a b"), ("3.3V", "3 3v"),
    ("😊 merhaba 😊", "merhaba"), ("", ""), ("!?.,;:-_", ""),
]
EMPTY = ["", "   ", "!!!", "?", "...", "\t", "—–", "😀", "'’`"]
LONG = ["a" * 100_000, "merhaba " * 10_000, "ğ" * 5000, "€" * 1000, "😀" * 500, "a" * 191 + "ş"]


@pytest.mark.parametrize("raw,expected", CASES)
def test_normalize(raw, expected):
    assert core.normalize(raw) == expected


def test_cpp_normalize_matches_expected(parity_binary):
    rows = cpp_harness.run_cpp(parity_binary, [raw.encode() for raw, _ in CASES])
    assert [row[7] for row in rows] == [expected for _, expected in CASES]


@pytest.mark.parametrize("raw", EMPTY)
def test_empty_or_punctuation_only_is_unknown(model, raw):
    result = model.classify(raw)
    assert (result.intent, result.top_class) == (-1, -1)


@pytest.mark.parametrize("raw", LONG, ids=lambda s: f"{len(s.encode())}bayt")
def test_very_long_input_is_truncated_on_a_character_boundary(model, parity_binary, raw):
    used = core.utf8_prefix(raw.encode())
    assert len(used) <= core.MAX_INPUT_BYTES
    used.decode("utf-8")  # karakter bölünmemiş olmalı
    result = model.classify(raw)
    assert result.truncated
    assert cpp_harness.run_cpp(parity_binary, [raw.encode()]) == cpp_harness.run_python(model, [raw.encode()])


def test_utf8_prefix_never_splits():
    raw = ("aşğüöçİı€😀" * 40).encode()
    for limit in range(1, 200):
        core.utf8_prefix(raw, limit).decode("utf-8")
