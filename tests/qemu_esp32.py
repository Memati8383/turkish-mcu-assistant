#!/usr/bin/env python3
"""Derlenmiş ESP32 firmware'ini Espressif QEMU'da çalıştırır, cümleleri seri porttan
gönderir ve cevapları Python tahminiyle (tahmin.py ile aynı kod) karşılaştırır.

    arduino-cli compile --fqbn esp32:esp32:esp32 --build-path build firmware/assistant
    python tests/qemu_esp32.py build/assistant.ino.merged.bin --qemu /yol/qemu-system-xtensa

QEMU: https://github.com/espressif/qemu/releases (qemu-xtensa). pytest bu dosyayı çalıştırmaz.
"""
from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asistan_core as core  # noqa: E402

READY = "Mesajını yazıp gönder"


def reader(stream, lines: queue.Queue) -> None:
    for raw in iter(stream.readline, b""):
        lines.put(raw.decode("utf-8", errors="replace").rstrip("\r\n"))


def wait_for(lines: queue.Queue, predicate, timeout: float, log: list[str]) -> str:
    end = time.time() + timeout
    while True:
        try:
            line = lines.get(timeout=max(0.01, end - time.time()))
        except queue.Empty:
            raise TimeoutError("\n".join(log[-20:])) from None
        log.append(line)
        if predicate(line):
            return line


def sentences() -> list[str]:
    data = json.loads((core.DATA_DIR / "mevcut_testler.json").read_text(encoding="utf-8"))
    extra = [s for s, _ in data["hata_ornekleri"]] + ["a " * 150 + "ledi yak"]
    return [s for s, _ in core.load_sentences(core.DATA_DIR / "test.json")] + extra


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path, help="assistant.ino.merged.bin")
    parser.add_argument("--qemu", default="qemu-system-xtensa")
    args = parser.parse_args()
    model = core.Model.load()
    with tempfile.TemporaryDirectory() as tmp:
        flash = Path(tmp) / "flash.bin"
        shutil.copy(args.image, flash)  # QEMU imaja yazar
        process = subprocess.Popen(
            [args.qemu, "-machine", "esp32", "-display", "none", "-monitor", "none", "-serial", "stdio",
             "-global", "driver=timer.esp32.timg,property=wdt_disable,value=true",
             "-drive", f"file={flash},if=mtd,format=raw"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=reader, args=(process.stdout, lines), daemon=True).start()
        log: list[str] = []
        differences, warnings, count = [], 0, 0
        try:
            start = time.time()
            wait_for(lines, lambda s: READY in s, 60, log)
            print(f"Açılış tamam ({time.time() - start:.1f} s)")
            for sentence in sentences():
                process.stdin.write(sentence.encode() + b"\n")
                process.stdin.flush()
                first = wait_for(lines, lambda s: s.startswith(("Niyet: ", "Uyarı")), 30, log)
                if first.startswith("Uyarı"):
                    warnings += 1
                    first = wait_for(lines, lambda s: s.startswith("Niyet: "), 30, log)
                answer = wait_for(lines, lambda s: s.startswith("Asistan: "), 30, log)
                expected = model.classify(sentence)
                got = (first[len("Niyet: "):], answer[len("Asistan: "):])
                if got != (model.label(expected), model.response(expected)):
                    differences.append((sentence, model.label(expected), got[0]))
                count += 1
        finally:
            process.kill()
    print(f"Gönderilen: {count} cümle, uzun satır uyarısı: {warnings}, Python'dan fark: {len(differences)}")
    for item in differences[:10]:
        print("  ", item)
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
