"""Türkçe MCU Asistanı: ortak Python çekirdeği (tek kaynak).

Normalizasyon, özellik çıkarımı, kural katmanı, karar ve model başlığının
okunup yazılması yalnızca buradadır. firmware/assistant/classifier.cpp bunun
birebir C++ karşılığıdır; tests/test_parity.py ikisini karşılaştırır.
Kural kelime listeleri (LEX_*) tek yerde, classifier.cpp'dedir; buradan okunur.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "veri"
INTENTS_FILE = DATA_DIR / "asistan.json"
SKETCH_DIR = ROOT / "firmware" / "assistant"
HEADER = SKETCH_DIR / "assistant_model.h"
CLASSIFIER_CPP = SKETCH_DIR / "classifier.cpp"

MAX_INPUT_BYTES = 192  # classifier.h: ASSISTANT_MAX_INPUT
NGRAM_SIZES = (2, 3, 4)
UNKNOWN_LABEL = "bilinmiyor"      # tahmin çıktısı
UNKNOWN_INTENT = "bilinmeyen"     # veri setindeki niyet adı
LED_ON_INTENT = "led_yakma"
LED_OFF_INTENT = "led_sondurme"
# Bu niyetler güvenlik/sorun bildirimidir; LED kuralı bunların üzerine yazmaz.
PROTECTED_INTENTS = ("voltaj_guvenligi", "kod_yardimi", "wifi_sorunu", "bluetooth_sorunu")
CONF_MARGIN = 0  # güven = (birinci - ikinci) logit farkı
CONF_PROB = 1    # güven = birinci sınıfın softmax olasılığı
CONF_NAMES = {CONF_MARGIN: "marj", CONF_PROB: "olasilik"}


# ---------------------------------------------------------------- normalizasyon

_LETTERS = {
    "ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g", "ı": "i", "İ": "i", "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s", "ü": "u", "Ü": "u", "â": "a", "Â": "a", "î": "i", "Î": "i",
    "û": "u", "Û": "u",
}
_IGNORED = frozenset("'`\u00b4\u2018\u2019")  # kesme işaretleri: "LED'i" -> "ledi"


def utf8_prefix(raw: bytes, limit: int = MAX_INPUT_BYTES) -> bytes:
    """UTF-8 karakterini bölmeden en fazla `limit` baytlık ön ek."""
    if len(raw) <= limit:
        return raw
    n = limit
    while n > 0 and limit - n < 3 and (raw[n] & 0xC0) == 0x80:
        n -= 1
    return raw[:n]


def normalize(text: str | bytes) -> str:
    """Türkçe harfleri ASCII'ye indirger, küçültür, noktalamayı boşluk yapar."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    out: list[str] = []
    gap = False
    for ch in text:
        if "a" <= ch <= "z" or "0" <= ch <= "9":
            c = ch
        elif "A" <= ch <= "Z":
            c = chr(ord(ch) + 32)
        elif ch in _LETTERS:
            c = _LETTERS[ch]
        elif ch in _IGNORED or "\u0300" <= ch <= "\u036f":
            continue
        else:
            gap = True
            continue
        if gap and out:
            out.append(" ")
        gap = False
        out.append(c)
    return "".join(out)


# ---------------------------------------------------------------- özellikler

def fnv1a(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def feature_indices(norm: str, buckets: int) -> np.ndarray:
    """"^" + norm + "$" üzerindeki 2-4 gramların kova numaraları (sıralı, tekil)."""
    s = ("^" + norm + "$").encode("ascii")
    seen = {fnv1a(s[i:i + n]) % buckets for n in NGRAM_SIZES for i in range(len(s) - n + 1)}
    return np.array(sorted(seen), dtype=np.int64)


# ---------------------------------------------------------------- kural katmanı

_LEX_NAMES = (
    "ON_STEMS", "OFF_STEMS", "ON_INTR", "OFF_INTR", "CMD_SUF", "INTR_CMD_SUF", "NOUN_SUF",
    "NEG_SUF", "BARE_SUF", "ON_STATE", "OFF_STATE", "DISI", "DEVRE", "HELP_POS", "HELP_NEG",
    "NEGATORS", "GEREK", "GEREK_NEG", "NOT", "QTAG", "AND", "SAKIN", "ACC", "TRAILING",
    "STRONG", "WEAK", "LED", "DISPLAY",
)


def load_lexicon(path: Path = CLASSIFIER_CPP) -> dict[str, tuple[str, ...]]:
    source = path.read_text(encoding="utf-8")
    pattern = r'^static const char LEX_(\w+)\[\]\s*PROGMEM\s*=\s*((?:"[^"\\]*"\s*)+);'
    lex = {
        name: tuple("".join(re.findall(r'"([^"]*)"', body)).split())
        for name, body in re.findall(pattern, source, re.M)
    }
    missing = set(_LEX_NAMES) ^ set(lex)
    if missing:
        raise RuntimeError(f"{path.name} içindeki LEX listeleri beklenenle uyuşmuyor: {sorted(missing)}")
    return lex


LEX = load_lexicon()


def _match_verb(token: str) -> tuple[int, str] | None:
    groups = (("ON_STEMS", 1, True), ("OFF_STEMS", -1, True), ("ON_INTR", 1, False), ("OFF_INTR", -1, False))
    for key, polarity, transitive in groups:
        for stem in LEX[key]:
            if not token.startswith(stem):
                continue
            suffix = token[len(stem):]
            if (transitive and (not suffix or suffix in LEX["CMD_SUF"])) or (
                    not transitive and suffix in LEX["INTR_CMD_SUF"]):
                return polarity, "cmd"
            for suffix_key, kind in (("NOUN_SUF", "noun"), ("NEG_SUF", "neg"), ("BARE_SUF", "bare")):
                if suffix in LEX[suffix_key]:
                    return polarity, kind
    return None


def led_polarity(tokens: list[str]) -> int:
    """0: LED eylemi yok, 1: yak, -1: söndür, 2: çelişkili."""
    n = len(tokens)
    mentions: list[list] = []  # [konum, yön, tür, olumsuz]
    for i, token in enumerate(tokens):
        verb = _match_verb(token)
        if verb:
            mentions.append([i, verb[0], verb[1], verb[1] == "neg"])
            continue
        polarity = 1 if token in LEX["ON_STATE"] else -1 if token in LEX["OFF_STATE"] else 0
        if not polarity:
            continue
        if token in LEX["DISI"] and (i == 0 or tokens[i - 1] not in LEX["DEVRE"]):
            continue
        for helper in tokens[i + 1:i + 3]:
            negative = helper in LEX["HELP_NEG"]
            if negative or helper in LEX["HELP_POS"]:
                mentions.append([i, polarity, "state", negative])
                break

    # Yalın -ma/-me: olumsuz emir mi, ad-fiil mi?
    sakin = any(t in LEX["SAKIN"] for t in tokens)
    for mention in mentions:
        if mention[2] != "bare":
            continue
        p = mention[0]
        trailing = all(t in LEX["TRAILING"] for t in tokens[p + 1:])
        accusative = any(t in LEX["ACC"] for t in tokens[:p])
        clash = False
        for other in mentions:
            if other[2] != "cmd" or other[1] == mention[1]:
                continue
            lo, hi = sorted((p, other[0]))
            if not any(t in LEX["AND"] for t in tokens[lo + 1:hi]):
                clash = True
        mention[3] = sakin or (accusative and trailing) or clash

    # "... istemiyorum", "... gerek yok": önceki eylemi tersine çevirir.
    for i, token in enumerate(tokens):
        negator = token in LEX["NEGATORS"] or (
            token in LEX["GEREK"] and i + 1 < n and tokens[i + 1] in LEX["GEREK_NEG"])
        if not negator:
            continue
        before = [m for m in mentions if m[0] < i]
        if before:
            before[-1][3] = not before[-1][3]

    # "X değil Y" / "X yerine Y": X düşer; ardından eylem yoksa X olumsuzlanır.
    d = -1
    for i, token in enumerate(tokens):
        if token in LEX["NOT"] and not (i + 1 < n and tokens[i + 1] in LEX["QTAG"]):
            d = i
    if d >= 0:
        if any(m[0] > d for m in mentions):
            mentions = [m for m in mentions if m[0] > d]
        else:
            before = [m for m in mentions if m[0] < d]
            if before:
                before[-1][3] = not before[-1][3]

    effective = {-m[1] if m[3] else m[1] for m in mentions}
    if not effective:
        return 0
    return effective.pop() if len(effective) == 1 else 2


def referents(tokens: list[str]) -> tuple[bool, bool]:
    """(güçlü, zayıf) LED/ışık göndergesi."""
    strong = weak = False
    for i, token in enumerate(tokens):
        if token.startswith(LEX["STRONG"]):
            display = (token.startswith(LEX["LED"]) and i + 1 < len(tokens)
                       and tokens[i + 1].startswith(LEX["DISPLAY"]))
            strong = strong or not display
        elif token.startswith(LEX["WEAK"]):
            weak = True
    return strong, weak


@dataclass(frozen=True)
class ClassIds:
    unknown: int
    led_on: int
    led_off: int
    protected: frozenset

    @classmethod
    def from_intents(cls, intents: list[str]) -> "ClassIds":
        return cls(
            intents.index(UNKNOWN_INTENT), intents.index(LED_ON_INTENT), intents.index(LED_OFF_INTENT),
            frozenset(intents.index(name) for name in PROTECTED_INTENTS),
        )


def apply_rules(ml: int, strong: bool, weak: bool, polarity: int, ids: ClassIds) -> int:
    """Model kararı (ml, -1: reddedildi) ile LED kuralını birleştirir."""
    is_led = ml in (ids.led_on, ids.led_off)
    if not strong and not weak:
        return -1 if is_led else ml  # ışık/LED geçmeyen cümleye LED yanıtı yok
    if polarity in (1, -1):
        if is_led or (strong and ml not in ids.protected):
            return ids.led_on if polarity == 1 else ids.led_off
        return ml
    if polarity == 2 and is_led:
        return -1  # çelişkili istek
    return ml


def decide(ml: int, tokens: list[str], ids: ClassIds) -> tuple[int, int]:
    """(niyet ya da -1, LED kural yönü)."""
    strong, weak = referents(tokens)
    polarity = led_polarity(tokens) if strong or weak else 0
    intent = apply_rules(ml, strong, weak, polarity, ids)
    return (-1 if intent == ids.unknown else intent), polarity


# ---------------------------------------------------------------- model

@dataclass
class Result:
    intent: int        # -1: bilinmiyor
    top_class: int
    best_score: int
    second_score: int
    confidence: float
    led_rule: int
    truncated: bool
    normalized: str


class Model:
    def __init__(self, intents, responses, weights, biases, scale, conf_kind, threshold):
        self.intents = list(intents)
        self.responses = list(responses)
        self.weights = np.asarray(weights, dtype=np.int8)  # sınıf x kova
        self.biases = np.asarray(biases, dtype=np.int16)
        self.scale = float(scale)
        self.conf_kind = int(conf_kind)
        self.threshold = float(threshold)
        self.buckets = self.weights.shape[1]
        self.ids = ClassIds.from_intents(self.intents)

    @classmethod
    def load(cls, path: Path = HEADER) -> "Model":
        return cls(**read_header(path))

    def scores(self, norm: str) -> list[int]:
        idx = feature_indices(norm, self.buckets)
        total = self.weights[:, idx].sum(axis=1, dtype=np.int32) + self.biases.astype(np.int32)
        return total.tolist()

    def confidence(self, scores: list[int], first: int, second: int) -> float:
        if self.conf_kind == CONF_MARGIN:
            return float(first - second) * self.scale
        total = 0.0
        for s in scores:  # sum() kullanılmaz: C++ döngüsüyle aynı yuvarlama gerekir
            total += math.exp(float(s - first) * self.scale)
        return 1.0 / total

    def top(self, norm: str) -> tuple[int, int, int, float]:
        """(en iyi sınıf, birinci skor, ikinci skor, güven)."""
        scores = self.scores(norm)
        best = max(range(len(scores)), key=scores.__getitem__)  # eşitlikte ilk sınıf
        first = scores[best]
        second = max(s for i, s in enumerate(scores) if i != best)
        return best, first, second, self.confidence(scores, first, second)

    def classify(self, text: str | bytes) -> Result:
        raw = text if isinstance(text, bytes) else text.encode("utf-8", errors="replace")
        used = utf8_prefix(raw)
        truncated = len(used) < len(raw)
        norm = normalize(used)
        if not norm:
            return Result(-1, -1, 0, 0, 0.0, 0, truncated, norm)
        best, first, second, confidence = self.top(norm)
        ml = best if confidence >= self.threshold and best != self.ids.unknown else -1
        intent, polarity = decide(ml, norm.split(" "), self.ids)
        return Result(intent, best, first, second, confidence, polarity, truncated, norm)

    def label(self, result: Result) -> str:
        return UNKNOWN_LABEL if result.intent < 0 else self.intents[result.intent]

    def response(self, result: Result) -> str:
        return self.responses[self.ids.unknown if result.intent < 0 else result.intent]

    def predict(self, text: str | bytes) -> str:
        return self.label(self.classify(text))


# ---------------------------------------------------------------- model başlığı

def c_string(text: str) -> bytes:
    """UTF-8 metni C dize sabitine çevirir (UTF-8 baytları aynen kalır)."""
    out = bytearray(b'"')
    escapes = {0x22: b'\\"', 0x5C: b"\\\\", 0x3F: b"\\?", 0x0A: b"\\n", 0x0D: b"\\r", 0x09: b"\\t"}
    for byte in text.encode("utf-8"):
        if byte in escapes:
            out += escapes[byte]
        elif byte < 0x20 or byte == 0x7F:
            out += b"\\%03o" % byte
        else:
            out.append(byte)
    out += b'"'
    return bytes(out)


def _c_unescape(literal: bytes) -> str:
    simple = {b'"': b'"', b"\\": b"\\", b"?": b"?", b"n": b"\n", b"r": b"\r", b"t": b"\t"}

    def replace(match: re.Match) -> bytes:
        code = match.group(1)
        return bytes([int(code, 8)]) if code[:1].isdigit() else simple[code]

    return re.sub(rb"\\([0-7]{3}|.)", replace, literal).decode("utf-8")


def _c_array(name: str, ctype: str, values: list[int], per_line: int = 16) -> str:
    rows = [", ".join(map(str, values[i:i + per_line])) for i in range(0, len(values), per_line)]
    body = ",\n  ".join(rows)
    return f"static const {ctype} {name}[{len(values)}] PROGMEM = {{\n  {body}\n}};"


def write_header(path: Path, intents, responses, weights, biases, scale, conf_kind, threshold,
                 note: str = "") -> None:
    weights = np.asarray(weights, dtype=np.int8)
    biases = np.asarray(biases, dtype=np.int16)
    classes, buckets = weights.shape
    ids = ClassIds.from_intents(list(intents))
    mask = sum(1 << i for i in ids.protected)
    lines = [
        "// Bu dosya train.py tarafından otomatik üretilir; elle düzenlemeyin.",
        *([f"// {note}"] if note else []),
        "#pragma once",
        "#include <stdint.h>",
        "#ifdef ARDUINO",
        "#include <pgmspace.h>",
        "#elif !defined(PROGMEM)",
        "#define PROGMEM",
        "#endif",
        f"static const int ASSISTANT_BUCKETS = {buckets};",
        f"static const int ASSISTANT_CLASSES = {classes};",
        f"static const double ASSISTANT_SCALE = {float(scale)!r};",
        f"static const int ASSISTANT_CONF_KIND = {int(conf_kind)};  // 0: marj (logit), 1: softmax olasılığı",
        f"static const double ASSISTANT_THRESHOLD = {float(threshold)!r};",
        f"static const int ASSISTANT_UNKNOWN = {ids.unknown};",
        f"static const int ASSISTANT_LED_ON = {ids.led_on};",
        f"static const int ASSISTANT_LED_OFF = {ids.led_off};",
        f"static const uint32_t ASSISTANT_PROTECTED_MASK = {mask:#x}UL;",
        _c_array("ASSISTANT_WEIGHTS", "int8_t", weights.ravel().tolist()),
        _c_array("ASSISTANT_BIASES", "int16_t", biases.tolist()),
    ]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    for prefix, table, texts in (("ASSISTANT_INTENT", "ASSISTANT_INTENTS", intents),
                                 ("ASSISTANT_RESPONSE", "ASSISTANT_RESPONSES", responses)):
        for i, text in enumerate(texts):
            data += f"static const char {prefix}_{i}[] PROGMEM = ".encode() + c_string(text) + b";\n"
        names = ", ".join(f"{prefix}_{i}" for i in range(len(texts)))
        data += f"static const char* const {table}[] PROGMEM = {{{names}}};\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def read_header(path: Path = HEADER) -> dict:
    data = path.read_bytes()
    text = data.decode("latin-1")  # her bayt bir karakter; dizeler bayt olarak geri alınır

    def number(name: str) -> str:
        match = re.search(rf"{name} = ([0-9a-fxA-FXe.+-]+?)(?:UL)?;", text)
        if not match:
            raise RuntimeError(f"{path.name}: {name} bulunamadı")
        return match.group(1)

    def array(name: str) -> list[int]:
        match = re.search(rf"{name}\[(\d+)\] PROGMEM = \{{(.*?)\}};", text, re.S)
        if not match:
            raise RuntimeError(f"{path.name}: {name} bulunamadı")
        values = [int(v) for v in re.findall(r"-?\d+", match.group(2))]
        if len(values) != int(match.group(1)):
            raise RuntimeError(f"{path.name}: {name} boyu uyuşmuyor")
        return values

    def strings(prefix: str, count: int) -> list[str]:
        found = dict(re.findall(rf'{prefix}_(\d+)\[\] PROGMEM = "((?:[^"\\]|\\.)*)";', text))
        return [_c_unescape(found[str(i)].encode("latin-1")) for i in range(count)]

    classes, buckets = int(number("ASSISTANT_CLASSES")), int(number("ASSISTANT_BUCKETS"))
    return dict(
        intents=strings("ASSISTANT_INTENT", classes),
        responses=strings("ASSISTANT_RESPONSE", classes),
        weights=np.array(array("ASSISTANT_WEIGHTS"), dtype=np.int8).reshape(classes, buckets),
        biases=np.array(array("ASSISTANT_BIASES"), dtype=np.int16),
        scale=float(number("ASSISTANT_SCALE")),
        conf_kind=int(number("ASSISTANT_CONF_KIND")),
        threshold=float(number("ASSISTANT_THRESHOLD")),
    )


# ---------------------------------------------------------------- veri ve ölçüm

def load_intents(path: Path = INTENTS_FILE) -> tuple[list[str], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [d["intent"] for d in data], [d["response"] for d in data]


def load_sentences(path: Path) -> list[tuple[str, str]]:
    """{niyet: [cümle, ...]} dosyasını (cümle, niyet) listesine çevirir."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [(sentence, intent) for intent, items in data.items() for sentence in items]


@dataclass
class Metrics:
    n_in: int
    correct: int
    wrong: int
    rejected: int
    n_oos: int
    oos_answered: int
    led_opposite: int

    @property
    def correct_rate(self) -> float:
        return self.correct / max(self.n_in, 1)

    @property
    def wrong_rate(self) -> float:
        return self.wrong / max(self.n_in, 1)

    @property
    def oos_rate(self) -> float:
        return self.oos_answered / max(self.n_oos, 1)

    def report(self) -> str:
        return (
            f"kapsam içi doğru niyet     : {self.correct}/{self.n_in} = %{100 * self.correct_rate:.1f}\n"
            f"kapsam içi yanlış cevap    : {self.wrong}/{self.n_in} = %{100 * self.wrong_rate:.1f}\n"
            f"kapsam içi reddedilen      : {self.rejected}/{self.n_in}\n"
            f"kapsam dışı cevaplanan     : {self.oos_answered}/{self.n_oos} = %{100 * self.oos_rate:.1f}\n"
            f"LED aç/kapat zıt eylem     : {self.led_opposite}"
        )


def measure(pairs: list[tuple[str, str]]) -> Metrics:
    """pairs: (beklenen niyet, tahmin). Beklenen 'bilinmeyen' = kapsam dışı."""
    inside = [(g, p) for g, p in pairs if g != UNKNOWN_INTENT]
    outside = [p for g, p in pairs if g == UNKNOWN_INTENT]
    reject = (UNKNOWN_LABEL, UNKNOWN_INTENT)
    correct = sum(g == p for g, p in inside)
    rejected = sum(p in reject for _, p in inside)
    return Metrics(
        n_in=len(inside),
        correct=correct,
        wrong=len(inside) - correct - rejected,
        rejected=rejected,
        n_oos=len(outside),
        oos_answered=sum(p not in reject for p in outside),
        led_opposite=sum({g, p} == {LED_ON_INTENT, LED_OFF_INTENT} for g, p in inside),
    )
