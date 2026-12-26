"""Gerçek C++ çekirdeğini bilgisayarda derleyip çalıştırma yardımcıları."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import astuple
from pathlib import Path

import asistan_core as core

HOST_DIR = Path(__file__).resolve().parent / "host"
CXXFLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]


def find_compiler() -> str | None:
    return shutil.which("g++") or shutil.which("clang++")


def compile_cpp(sources: list[Path], output: Path, include_dirs: list[Path]) -> None:
    command = [find_compiler(), *CXXFLAGS, *(f"-I{d}" for d in include_dirs), *map(str, sources),
               "-o", str(output)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"C++ derlemesi başarısız:\n{done.stderr[:4000]}")


def build_parity(output_dir: Path, sketch_dir: Path = core.SKETCH_DIR) -> Path:
    binary = output_dir / "parity"
    compile_cpp([HOST_DIR / "parity_main.cpp", sketch_dir / "classifier.cpp"], binary, [sketch_dir])
    return binary


def build_ino(output_dir: Path, sketch_dir: Path = core.SKETCH_DIR) -> Path:
    """Gerçek assistant.ino + classifier.cpp, Arduino taklidiyle."""
    binary = output_dir / "ino"
    compile_cpp([HOST_DIR / "ino_main.cpp", sketch_dir / "classifier.cpp"], binary, [HOST_DIR, sketch_dir])
    return binary


def run_ino(binary: Path, events: list[tuple[int, bytes]]) -> str:
    """events: (önceki bekleme ms, gönderilen baytlar). Seri çıktıyı döndürür."""
    payload = "".join(f"{wait} {data.hex() or '-'}\n" for wait, data in events).encode("ascii")
    done = subprocess.run([str(binary)], input=payload, capture_output=True, check=True, timeout=60)
    return done.stdout.decode("utf-8", errors="strict").replace("\r\n", "\n")


def run_cpp(binary: Path, inputs: list[bytes]) -> list[tuple]:
    """(intent, top, birinci, ikinci, güven, kural, kesildi, normalize) listesi."""
    payload = "".join(raw.hex() + "\n" for raw in inputs).encode("ascii")
    done = subprocess.run([str(binary)], input=payload, capture_output=True, check=True)
    rows = []
    for line in done.stdout.decode("ascii").splitlines():
        f = line.split("\t")
        rows.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[4]), int(f[5]), bool(int(f[6])), f[7]))
    assert len(rows) == len(inputs), f"C++ {len(rows)} satır döndürdü, beklenen {len(inputs)}"
    return rows


def run_python(model: core.Model, inputs: list[bytes]) -> list[tuple]:
    return [astuple(model.classify(raw)) for raw in inputs]
