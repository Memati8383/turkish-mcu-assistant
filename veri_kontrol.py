#!/usr/bin/env python3
"""Veri setleri arasında aynı ya da neredeyse aynı cümle var mı denetler.

    python veri_kontrol.py        # ihlal varsa listeler ve 1 koduyla çıkar

"Aynı/neredeyse aynı" (normalizasyondan sonra, dolgu sözcükleri atılarak):
  * birebir aynı metin (boşluklar yok sayılır),
  * aynı kelimeler, farklı sıra,
  * tek harf ekleme/silme/değiştirme/yer değiştirme (en az 5 harf;
    DISTINCT_PAIRS'teki ayrı sözcükler hariç),
  * en az 4 kelimelik iki cümlede kelime kümesi örtüşmesi >= 0.8.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import asistan_core as core

FILLERS = frozenset("acaba ya yaa lutfen peki bi bir hocam abi kanka sana bana hadi su bu cok".split())
MIN_PER_INTENT = 40     # train + dev, farklı cümle
MIN_TEST_PER_INTENT = 10
MIN_OOS = 300           # train + dev
MIN_OOS_TEST = 100
# Tek harf farklı ama ayrı sözcükler (yazım hatası değil): tek harf kuralı uygulanmaz.
DISTINCT_PAIRS = frozenset({("gunaydin", "tunaydin")})
# Mevcut testlerdeki yazım hatalı cümlelerin doğru biçimleri: eğitimde bulunabilir.
CANONICAL = frozenset(["selam", "nasilsin", "tesekkur", "yardim", "arduino nedir",
                       "python nedir", "wifi baglanmiyor", "led nasil yakilir"])


@dataclass(frozen=True)
class Item:
    sentence: str
    label: str
    source: str
    joined: str
    bag: str
    tokens: frozenset
    count: int


def make_item(sentence: str, label: str, source: str) -> Item:
    words = core.normalize(sentence).split()
    kept = [w for w in words if w not in FILLERS] or words
    return Item(sentence, label, source, "".join(kept), " ".join(sorted(kept)), frozenset(kept), len(kept))


def within_one(a: str, b: str) -> bool:
    """Damerau-Levenshtein uzaklığı <= 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        swapped = i + 1 < len(a) and a[i] == b[i + 1] and a[i + 1] == b[i] and a[i + 2:] == b[i + 2:]
        return a[i + 1:] == b[i + 1:] or swapped
    longer, shorter = (a, b) if len(a) > len(b) else (b, a)
    return longer[i + 1:] == shorter[i:]


def similarity(a: Item, b: Item, check_typo: bool) -> str | None:
    if a.joined == b.joined:
        return "aynı"
    if a.bag == b.bag:
        return "kelime sırası"
    if (check_typo and min(len(a.joined), len(b.joined)) >= 5 and within_one(a.joined, b.joined)
            and tuple(sorted((a.joined, b.joined))) not in DISTINCT_PAIRS):
        return "tek harf farkı"
    if min(a.count, b.count) >= 4 and len(a.tokens & b.tokens) / len(a.tokens | b.tokens) >= 0.8:
        return "kelime örtüşmesi >= 0.8"
    return None


def load(name: str) -> list[Item]:
    pairs = core.load_sentences(core.DATA_DIR / f"{name}.json")
    return [make_item(s, label, name) for s, label in pairs]


def existing_test_items() -> tuple[list[Item], list[Item]]:
    """(genel cümleler, yazım hatası cümleleri). asistan.json örnekleri hariç tutulur."""
    data = json.loads((core.DATA_DIR / "mevcut_testler.json").read_text(encoding="utf-8"))
    original = {core.normalize(e) for d in asistan_data() for e in d["examples"]}
    general = [*data["normalizasyon"], *data["kapsam_disi"], *data["kisa"],
               *(s for s, _ in data["karisik"]),
               *(s for s, _ in data["hata_ornekleri"] if core.normalize(s) not in original)]
    typos = [s for s, _ in data["yazim_hatasi"]]
    make = lambda s: make_item(s, "?", "mevcut_testler")
    return [make(s) for s in general if core.normalize(s)], [make(s) for s in typos]


def asistan_data() -> list[dict]:
    return json.loads(core.INTENTS_FILE.read_text(encoding="utf-8"))


def check() -> tuple[list[str], list[str]]:
    """(ihlaller, bilgi satırları)."""
    train, dev, test = load("train"), load("dev"), load("test")
    general, typos = existing_test_items()
    problems: list[str] = []
    info: list[str] = []
    pool = train + dev

    def report(a: Item, b: Item, reason: str) -> None:
        problems.append(f"{a.source}[{a.label}] {a.sentence!r}  ~  {b.source}[{b.label}] {b.sentence!r}: {reason}")

    for a in pool:                                   # A) eğitim/dev <-> test
        for b in test:
            if reason := similarity(a, b, check_typo=True):
                report(a, b, reason)
    for a in pool:                                   # B) eğitim/dev <-> mevcut testler
        for b in general:
            if reason := similarity(a, b, check_typo=False):
                report(a, b, reason)
        for b in typos:
            canonical = core.normalize(a.sentence) in CANONICAL
            if reason := similarity(a, b, check_typo=not canonical):
                report(a, b, reason)
    for a in train:                                  # C) train <-> dev
        for b in dev:
            if reason := similarity(a, b, check_typo=a.label == b.label):
                report(a, b, reason)
    for items in (train, dev, test):                 # D) küme içi tekrar
        seen: dict[str, Item] = {}
        for a in items:
            key = core.normalize(a.sentence)
            if not key and a.source != "test":
                problems.append(f"{a.source}: normalize edilince boş: {a.sentence!r}")
            elif key in seen:
                report(a, seen[key], "küme içinde tekrar")
            seen[key] = a

    intents = [d["intent"] for d in asistan_data()]  # E) sayılar
    for name, items in (("train", train), ("dev", dev), ("test", test)):
        extra = {a.label for a in items} - set(intents)
        if extra:
            problems.append(f"{name}: bilinmeyen niyet adları {sorted(extra)}")
    for intent in intents:
        distinct = len({a.joined for a in pool if a.label == intent})
        tested = sum(a.label == intent for a in test)
        oos = intent == core.UNKNOWN_INTENT
        need, need_test = (MIN_OOS, MIN_OOS_TEST) if oos else (MIN_PER_INTENT, MIN_TEST_PER_INTENT)
        info.append(f"{intent:18} train+dev farklı: {distinct:4}   test: {tested}")
        if distinct < need:
            problems.append(f"{intent}: train+dev'de {distinct} farklı cümle, en az {need} gerekli")
        if tested < need_test:
            problems.append(f"{intent}: testte {tested} cümle, en az {need_test} gerekli")

    present = {core.normalize(a.sentence) for a in pool}   # F) asistan.json örnekleri
    blocked = {b.joined for b in general + typos}
    for d in asistan_data():
        for example in d["examples"]:
            if core.normalize(example) in present:
                continue
            if make_item(example, "?", "").joined in blocked:
                info.append(f"asistan.json örneği mevcut testlerde geçtiği için eğitim dışı: {example!r}")
            else:
                problems.append(f"asistan.json[{d['intent']}] örneği eğitim verisinde yok: {example!r}")
    return problems, info


def main() -> int:
    problems, info = check()
    print("\n".join(info))
    if problems:
        print(f"\n{len(problems)} ihlal:")
        print("\n".join(problems))
        return 1
    print("\nTEMİZ: setler arasında aynı/neredeyse aynı cümle yok, sayı koşulları sağlanıyor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
