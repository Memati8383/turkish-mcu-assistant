#!/usr/bin/env python3
"""stdin'den UTF-8 okur, her satırda bir cümle. Her girdi satırı için tek satır yazar:
niyet adı ya da "bilinmiyor". Cihazla aynı model, eşik ve kuralları kullanır.

    echo "ledi aç" | python tahmin.py
"""
import sys

import asistan_core as core


def main() -> None:
    model = core.Model.load()
    out = sys.stdout.buffer
    for number, raw in enumerate(sys.stdin.buffer):
        if raw.endswith(b"\n"):
            raw = raw[:-1]
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if number == 0 and raw.startswith(b"\xef\xbb\xbf"):  # Windows BOM
            raw = raw[3:]
        out.write(model.predict(raw).encode("ascii") + b"\n")
        out.flush()


if __name__ == "__main__":
    main()
