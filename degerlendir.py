#!/usr/bin/env python3
"""Etiketli bir JSON dosyasında ({niyet: [cümle, ...]}; kapsam dışı: "bilinmeyen")
cihazla aynı model, eşik ve kurallarla ölçüm yapar ve kabul kriterlerini denetler.

    python degerlendir.py                      # veri/test.json
    python degerlendir.py benim_setim.json --hatalar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import asistan_core as core

# Kabul kriterleri (görev tanımından; değiştirilmez).
MIN_CORRECT = 0.90
MAX_WRONG = 0.05
MAX_OOS = 0.10
MAX_LED_OPPOSITE = 0


def criteria(m: core.Metrics) -> list[tuple[str, str, str, bool]]:
    return [
        ("Kapsam içi doğru niyet", f"%{100 * m.correct_rate:.1f}", ">= %90", m.correct_rate >= MIN_CORRECT),
        ("Kapsam içi yanlış niyetle cevap", f"%{100 * m.wrong_rate:.1f}", "<= %5", m.wrong_rate <= MAX_WRONG),
        ("Kapsam dışı cümleye cevap", f"%{100 * m.oos_rate:.1f}", "<= %10", m.oos_rate <= MAX_OOS),
        ("LED aç/kapat zıt eylem", str(m.led_opposite), "0", m.led_opposite <= MAX_LED_OPPOSITE),
    ]


def evaluate(model: core.Model, path: Path) -> tuple[core.Metrics, list[tuple[str, str, str]]]:
    rows = [(s, gold, model.predict(s)) for s, gold in core.load_sentences(path)]
    metrics = core.measure([(gold, pred) for _, gold, pred in rows])
    ok = lambda gold, pred: pred == gold or (gold == core.UNKNOWN_INTENT and pred == core.UNKNOWN_LABEL)
    return metrics, [row for row in rows if not ok(row[1], row[2])]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dosya", nargs="?", type=Path, default=core.DATA_DIR / "test.json")
    parser.add_argument("--hatalar", action="store_true", help="hatalı cümleleri de yazdır")
    args = parser.parse_args()
    metrics, errors = evaluate(core.Model.load(), args.dosya)
    print(f"Dosya: {args.dosya}\n{metrics.report()}\n")
    results = criteria(metrics)
    for name, value, target, passed in results:
        print(f"  {'GEÇTİ ' if passed else 'KALDI '} {name:34} {value:>7}  (hedef {target})")
    if args.hatalar:
        print(f"\n{len(errors)} hata:")
        for sentence, gold, pred in errors:
            print(f"  {sentence!r}: beklenen {gold}, gelen {pred}")
    return 0 if all(passed for *_, passed in results) else 1


if __name__ == "__main__":
    sys.exit(main())
