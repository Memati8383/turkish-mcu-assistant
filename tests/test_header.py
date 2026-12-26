"""Üretilen başlık: derlenebilirlik, UTF-8 kaçışları, boyut."""
import subprocess

import numpy as np

import asistan_core as core
import cpp_harness


def test_header_declares_types_and_progmem():
    text = core.HEADER.read_text(encoding="utf-8")
    assert "#include <stdint.h>" in text
    assert "ASSISTANT_WEIGHTS[" in text and "] PROGMEM = {" in text


def test_weights_fit_in_64_kb(model):
    assert model.weights.size <= 64 * 1024


def test_header_compiles_on_its_own(build_dir):
    source = build_dir / "alone.cpp"
    source.write_text('#include "assistant_model.h"\nint main() { return ASSISTANT_CLASSES == 0; }\n')
    cpp_harness.compile_cpp([source], build_dir / "alone", [core.SKETCH_DIR])


def tricky_responses(count):
    return [f'yanıt {i} 😊 "tırnak" \\ ters ??= satır\nyeni\tsekme\x01son İıŞğ' for i in range(count)]


def test_tricky_text_round_trips_and_output_folder_is_created(tmp_path):
    intents, _ = core.load_intents()
    header = tmp_path / "olmayan" / "klasor" / "assistant_model.h"  # yazıcı klasörü oluşturmalı
    responses = tricky_responses(len(intents))
    core.write_header(header, intents, responses, np.zeros((len(intents), 512)), np.zeros(len(intents)),
                      0.01, core.CONF_PROB, 0.5)
    assert core.read_header(header)["responses"] == responses


def test_tricky_text_survives_the_cpp_compiler(build_dir):
    intents, _ = core.load_intents()
    folder = build_dir / "kacis"
    responses = tricky_responses(len(intents))
    core.write_header(folder / "assistant_model.h", intents, responses, np.zeros((len(intents), 512)),
                      np.zeros(len(intents)), 0.01, core.CONF_PROB, 0.5)
    source = folder / "yazdir.cpp"
    source.write_text('#include <stdio.h>\n#include "assistant_model.h"\nint main() {\n'
                      "  for (int i = 0; i < ASSISTANT_CLASSES; ++i) {\n"
                      "    fputs(ASSISTANT_RESPONSES[i], stdout);\n    fputc(0, stdout);\n  }\n}\n")
    cpp_harness.compile_cpp([source], folder / "yazdir", [folder])
    output = subprocess.run([str(folder / "yazdir")], capture_output=True, check=True).stdout
    assert output.replace(b"\r\n", b"\n").split(b"\0")[:-1] == [r.encode() for r in responses]
