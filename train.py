#!/usr/bin/env python3
"""Modeli dev üzerinde seçer, train+dev ile yeniden eğitir, C başlığını yazar.

    python train.py

Girdi : veri/asistan.json (niyet adları, yanıtlar), veri/train.json, veri/dev.json
Çıktı : firmware/assistant/assistant_model.h
veri/test.json bu betik tarafından okunmaz.
"""
from __future__ import annotations

import time

import numpy as np

import asistan_core as core

BUCKET_GRID = (512, 1024, 2048)
EPOCH_GRID = (50, 100, 200, 300, 500, 800)
LR = 0.05       # tam-yığın Adam
L2 = 1e-3       # yalnız ağırlıklara (LR ve L2 kısa bir dev denemesiyle sabitlendi)
# "bilinmeyen" örneklerinin kayıp ağırlığı (sınıf çok kalabalık): dev'de seçilir.
UNKNOWN_WEIGHT_GRID = (1.0, 0.5, 0.25)
# Seçim sınırları: test hedeflerinden (%5 yanlış, %10 kapsam dışı) bilerek daha sıkı.
DEV_MAX_WRONG = 0.04
DEV_MAX_OOS = 0.08
THRESHOLDS = {
    core.CONF_MARGIN: np.round(np.arange(0.0, 8.001, 0.05), 2),
    core.CONF_PROB: np.round(np.arange(0.0, 0.996, 0.005), 3),
}


def matrix(sentences: list[str], buckets: int) -> np.ndarray:
    x = np.zeros((len(sentences), buckets), dtype=np.float32)
    for i, sentence in enumerate(sentences):
        x[i, core.feature_indices(core.normalize(sentence), buckets)] = 1.0
    return x


def train(x: np.ndarray, y: np.ndarray, class_weight: np.ndarray, checkpoints, lr=LR, l2=L2):
    """(epoch, W, b) üretir. Dışbükey problem, sıfırdan başlar: sonuç tekrarlanabilir."""
    classes = len(class_weight)
    w = np.zeros((classes, x.shape[1]), np.float32)
    b = np.zeros(classes, np.float32)
    moments = [np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)]
    target = np.eye(classes, dtype=np.float32)[y]
    checkpoints = set(checkpoints)
    sample = class_weight[y].astype(np.float32)
    sample = (sample / sample.sum())[:, None]
    for epoch in range(1, max(checkpoints) + 1):
        z = x @ w.T + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - target) * sample
        for param, grad, m, v in ((w, g.T @ x + l2 * w, moments[0], moments[1]),
                                  (b, g.sum(axis=0), moments[2], moments[3])):
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            step = lr * np.sqrt(1 - 0.999 ** epoch) / (1 - 0.9 ** epoch)
            param -= np.float32(step) * m / (np.sqrt(v) + 1e-8)
        if epoch in checkpoints:
            yield epoch, w.copy(), b.copy()


def quantize(w: np.ndarray, b: np.ndarray):
    """Ağırlıklar int8, sapmalar int16; ortak ölçek yalnız ağırlıklardan."""
    scale = float(np.abs(w).max()) / 127.0
    wi = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    bi = np.clip(np.rint(b / scale), -32767, 32767).astype(np.int16)
    return wi, bi, scale


class DevSet:
    """Dev cümlelerinin modelden bağımsız parçaları (bir kez hesaplanır)."""

    def __init__(self, pairs: list[tuple[str, str]], intents: list[str]):
        self.gold = [label for _, label in pairs]
        self.norm = [core.normalize(s) for s, _ in pairs]
        self.ids = core.ClassIds.from_intents(intents)
        self.intents = intents
        self.rules = []
        for norm in self.norm:
            tokens = norm.split(" ")
            strong, weak = core.referents(tokens)
            self.rules.append((strong, weak, core.led_polarity(tokens) if strong or weak else 0))

    def evaluate(self, wi, bi, scale, conf_kind) -> list[tuple[float, core.Metrics]]:
        """Her eşik için ölçüm; cihazla aynı karar kodu, nicemlenmiş ağırlıklar."""
        model = core.Model(self.intents, self.intents, wi, bi, scale, conf_kind, 0.0)
        confidence, accepted, rejected = [], [], []
        for norm, (strong, weak, polarity) in zip(self.norm, self.rules):
            best, _, _, conf = model.top(norm)
            confidence.append(conf)
            for bucket, ml in ((accepted, best if best != self.ids.unknown else -1), (rejected, -1)):
                final = core.apply_rules(ml, strong, weak, polarity, self.ids)
                unknown = final < 0 or final == self.ids.unknown
                bucket.append(core.UNKNOWN_LABEL if unknown else self.intents[final])
        confidence = np.array(confidence)
        results = []
        for threshold in THRESHOLDS[conf_kind]:
            predictions = [a if c >= threshold else r for a, r, c in zip(accepted, rejected, confidence)]
            results.append((float(threshold), core.measure(list(zip(self.gold, predictions)))))
        return results


def weights_for(intents: list[str], unknown_weight: float) -> np.ndarray:
    weight = np.ones(len(intents), np.float32)
    weight[intents.index(core.UNKNOWN_INTENT)] = unknown_weight
    return weight


def key(m: core.Metrics) -> tuple:
    """Büyük olan iyi: önce sınırlar, sonra doğru sayısı, sonra daha az yanlış yanıt."""
    violation = (max(0.0, m.wrong_rate - DEV_MAX_WRONG) + max(0.0, m.oos_rate - DEV_MAX_OOS)
                 + m.led_opposite)
    return (violation == 0, -round(violation, 9), m.correct, -m.oos_answered, -m.wrong)


def best_threshold(results) -> tuple[float, core.Metrics]:
    top = max(key(m) for _, m in results)
    plateau = [(t, m) for t, m in results if key(m) == top]
    return plateau[len(plateau) // 2]  # aynı sonucu veren aralığın ortası


def select(train_pairs, dev_pairs, intents, verbose=True) -> dict:
    index = {name: i for i, name in enumerate(intents)}
    y = np.array([index[label] for _, label in train_pairs])
    dev = DevSet(dev_pairs, intents)
    best_rows: dict[tuple, dict] = {}  # (kova, epoch, ölçü) için en iyi ağırlık
    for buckets in BUCKET_GRID:
        x = matrix([s for s, _ in train_pairs], buckets)
        for unknown_weight in UNKNOWN_WEIGHT_GRID:
            for epoch, w, b in train(x, y, weights_for(intents, unknown_weight), EPOCH_GRID):
                wi, bi, scale = quantize(w, b)
                for conf_kind in (core.CONF_MARGIN, core.CONF_PROB):
                    threshold, m = best_threshold(dev.evaluate(wi, bi, scale, conf_kind))
                    row = dict(buckets=buckets, epoch=epoch, conf_kind=conf_kind, threshold=threshold,
                               unknown_weight=unknown_weight, metrics=m)
                    slot = (buckets, epoch, conf_kind)
                    if slot not in best_rows or key(m) > key(best_rows[slot]["metrics"]):
                        best_rows[slot] = row
    rows = [best_rows[slot] for slot in sorted(best_rows)]
    chosen = max(rows, key=lambda r: key(r["metrics"]))  # eşitlikte küçük model, az epoch
    if verbose:
        print(f"Dev: {sum(g != core.UNKNOWN_INTENT for g in dev.gold)} kapsam içi, "
              f"{sum(g == core.UNKNOWN_INTENT for g in dev.gold)} kapsam dışı. Sınır: yanlış <= "
              f"%{100 * DEV_MAX_WRONG:.0f}, kapsam dışı cevap <= %{100 * DEV_MAX_OOS:.0f}, LED zıt = 0")
        print("Her satır: o kova/epoch/ölçü için en iyi bilinmeyen ağırlığı ve eşik.")
        print("kova  epoch  ölçü      ağırlık   eşik  doğru%  yanlış%  KD-cevap%  LED-zıt  sınır içi")
        for r in rows:
            m = r["metrics"]
            print(f"{r['buckets']:4}  {r['epoch']:5}  {core.CONF_NAMES[r['conf_kind']]:8}  "
                  f"{r['unknown_weight']:7.2f}  {r['threshold']:5.3f}  {100 * m.correct_rate:6.1f}  "
                  f"{100 * m.wrong_rate:7.1f}  {100 * m.oos_rate:9.1f}  {m.led_opposite:7}  "
                  f"{'evet' if key(m)[0] else 'hayır'}{'  <== SEÇİLDİ' if r is chosen else ''}")
    return chosen


def main() -> None:
    start = time.time()
    intents, responses = core.load_intents()
    train_pairs = core.load_sentences(core.DATA_DIR / "train.json")
    dev_pairs = core.load_sentences(core.DATA_DIR / "dev.json")
    print(f"train: {len(train_pairs)} cümle, dev: {len(dev_pairs)} cümle, {len(intents)} niyet")

    chosen = select(train_pairs, dev_pairs, intents)

    pairs = train_pairs + dev_pairs  # seçim bitti: tüm veriyle yeniden eğit
    index = {name: i for i, name in enumerate(intents)}
    x = matrix([s for s, _ in pairs], chosen["buckets"])
    y = np.array([index[label] for _, label in pairs])
    weight = weights_for(intents, chosen["unknown_weight"])
    (_, w, b), = train(x, y, weight, [chosen["epoch"]])
    wi, bi, scale = quantize(w, b)
    note = (f"kova={chosen['buckets']} epoch={chosen['epoch']} güven={core.CONF_NAMES[chosen['conf_kind']]} "
            f"eşik={chosen['threshold']} bilinmeyen-ağırlığı={chosen['unknown_weight']} l2={L2} "
            f"eğitim cümlesi={len(pairs)}")
    core.write_header(core.HEADER, intents, responses, wi, bi, scale, chosen["conf_kind"],
                      chosen["threshold"], note=note)
    print(f"\nSon model (train+dev, {len(pairs)} cümle): {note}")
    print(f"Ağırlık dizisi: {wi.size} bayt flash; başlık: {core.HEADER}")
    print(f"Süre: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
