#!/usr/bin/env python3
"""Teşhis ve dayanıklılık testi. Herhangi bir denetim başarısızsa 1 koduyla çıkar.

    python test_stress.py

Cümleler ve beklentiler veri/mevcut_testler.json'dadır (eğitimden önce yazıldı;
eğitim verisinde bulunmadıklarını veri_kontrol.py denetler).
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import asistan_core as core

sys.path.insert(0, str(core.ROOT / "tests"))
import cpp_harness  # noqa: E402

NORMALIZED = {  # girdi -> beklenen normalizasyon (elle yazıldı)
    "Merhaba": "merhaba", "İSTANBUL'da hava nasıl?": "istanbulda hava nasil", "Iğdır ığdır": "igdir igdir",
    "ÇĞİÖŞÜ çğıöşü": "cgiosu cgiosu", "ESP32 NEDİR": "esp32 nedir", "teşekkür ederim!!!": "tesekkur ederim",
    "  çok   boşluklu  ": "cok bosluklu", "ğğğğğ": "ggggg", "12345": "12345", "": "", "!!!": "", "a": "a",
}
failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)
        print(f"  BAŞARISIZ: {message}")


def show(model: core.Model, sentence: str) -> str:
    result = model.classify(sentence)
    label = model.label(result)
    print(f"    {sentence[:40]!r:44} -> {label:18} güven={result.confidence:.3f}")
    return label


def fuzz_inputs(count: int) -> list[bytes]:
    rng = random.Random(123)
    alphabet = "abcçdefgğhıijklmnoöprsştuüvyzABCİIĞÜŞÖÇ0123456789 '’.,;:!?-_()\"\\€😀"
    inputs = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 250))).encode() for _ in range(count)]
    inputs += [bytes(rng.randrange(256) for _ in range(rng.randint(0, 260))) for _ in range(count // 4)]
    inputs += [b"", b" ", b"\t\n", b"!!!", b"^$", ("merhaba " * 300).encode(), b"a" * 5000, b"a" * 192, b"a" * 193]
    return inputs


def main() -> int:
    model = core.Model.load()
    data = json.loads((core.DATA_DIR / "mevcut_testler.json").read_text(encoding="utf-8"))
    intents, responses = core.load_intents()

    print("[1] Başlık tutarlılığı")
    check(model.intents == intents, "başlıktaki niyetler asistan.json ile aynı değil")
    check(model.responses == responses, "başlıktaki yanıtlar asistan.json ile aynı değil (train.py çalıştırın)")
    print(f"    {len(model.intents)} niyet, {model.buckets} kova, ölçü={core.CONF_NAMES[model.conf_kind]}, "
          f"eşik={model.threshold}")

    print("[2] Normalizasyon")
    for raw in data["normalizasyon"]:
        got = core.normalize(raw)
        check(got == NORMALIZED[raw], f"normalize({raw!r}) = {got!r}, beklenen {NORMALIZED[raw]!r}")

    print("[3] Yazım hataları (en az 8/10 doğru)")
    correct = sum(show(model, s) == gold for s, gold in data["yazim_hatasi"])
    print(f"    doğru: {correct}/{len(data['yazim_hatasi'])}")
    check(correct >= 8, f"yazım hatası doğru sayısı {correct} < 8")

    print("[4] Kapsam dışı (en fazla 1 cevap) ve kısa girdiler (en fazla 1 cevap)")
    for key in ("kapsam_disi", "kisa"):
        answered = sum(show(model, s) != core.UNKNOWN_LABEL for s in data[key])
        print(f"    cevaplanan: {answered}/{len(data[key])}")
        check(answered <= 1, f"{key}: {answered} cümle cevaplandı")

    print("[5] Karışık cümleler ve hata örnekleri")
    for sentence, accepted in data["karisik"]:
        label = show(model, sentence)
        check(label in accepted, f"{sentence!r}: {label}, beklenen {accepted}")
    for sentence, gold in data["hata_ornekleri"]:
        label = show(model, sentence)
        check(label == gold, f"{sentence!r}: {label}, beklenen {gold}")

    inputs = fuzz_inputs(2000)
    print(f"[6] Fuzz: {len(inputs)} girdi; Python ve C++ birebirliği")
    python_rows = cpp_harness.run_python(model, inputs)  # çökerse test zaten başarısız olur
    answered = sum(row[0] >= 0 for row in python_rows)
    print(f"    Python çökmedi; cevaplanan rastgele girdi: {answered}")
    if cpp_harness.find_compiler() is None:
        print("    ATLANDI: g++ bulunamadı, C++ birebirlik denetimi yapılmadı")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            binary = cpp_harness.build_parity(Path(tmp))
            differences = sum(c != p for c, p in zip(cpp_harness.run_cpp(binary, inputs), python_rows))
        print(f"    C++ farkı: {differences}")
        check(differences == 0, f"Python ile C++ arasında {differences} fark")

    print("\n" + ("TÜM DENETİMLER GEÇTİ" if not failures else f"{len(failures)} DENETİM BAŞARISIZ:"))
    for message in failures:
        print("  -", message)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
