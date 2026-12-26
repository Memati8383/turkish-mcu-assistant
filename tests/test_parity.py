"""Python ile bilgisayarda derlenen gerçek C++ çekirdeği: aynı niyet, aynı skor."""
import json
import random
import re
import shutil

import asistan_core as core
import cpp_harness

WORDS = ("led ledi isigi ışığı lambayı ampul gpio pin tv ekran yak yakma yakın aç açar misin açık kapat "
         "kapatma kapalı söndür söndürme sönsün yansın yanmasın kalsın kalmasın bırak bırakma yap yapma et "
         "değil yerine mi ve sakın istemiyorum gerek yok devre dışı aktif pasif şunu bunu lütfen nasıl kodu "
         "yanıp sönük led'i LED'İ wifi kod volt 5v nedir esp32 kapayın kapar yakabilir açılsın yakıp").split()
ALPHABET = "abcçdefgğhıijklmnoöprsştuüvyzABCİIĞÜŞÖÇâîûÂÎÛ0123456789 '’‘`´.,;:!?-_()\\\"\u0307\u0327ñ€😀"


def parity_inputs() -> list[bytes]:
    rng = random.Random(2024)
    inputs = [s.encode() for name in ("train", "dev", "test")
              for s, _ in core.load_sentences(core.DATA_DIR / f"{name}.json")]
    data = json.loads((core.DATA_DIR / "mevcut_testler.json").read_text(encoding="utf-8"))
    inputs += [s.encode() for s in data["normalizasyon"] + data["kapsam_disi"] + data["kisa"]]
    inputs += [" ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 6))).encode() for _ in range(2000)]
    inputs += ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 250))).encode() for _ in range(1500)]
    inputs += [bytes(rng.randrange(256) for _ in range(rng.randint(0, 260))) for _ in range(500)]
    inputs += [b"", b"   ", b"a" * 5000, ("ğ" * 120).encode(), ("a" * 191 + "ş").encode(),
               ("a" * 190 + "€€").encode(), ("a" * 189 + "😀x").encode()]
    return inputs


def assert_identical(model, binary, inputs):
    cpp = cpp_harness.run_cpp(binary, inputs)
    python = cpp_harness.run_python(model, inputs)
    differences = [(inputs[i], c, p) for i, (c, p) in enumerate(zip(cpp, python)) if c != p]
    assert not differences, f"{len(differences)}/{len(inputs)} fark; ilk üçü: {differences[:3]}"


def test_python_and_cpp_give_identical_results(model, parity_binary):
    inputs = parity_inputs()
    assert len(inputs) >= 1000
    assert_identical(model, parity_binary, inputs)


def test_margin_confidence_branch_is_identical(build_dir):
    """Başlık marj ölçüsüyle yeniden yazılır; C++'ın diğer güven kolu da sınanır."""
    sketch = build_dir / "marj"
    sketch.mkdir(exist_ok=True)
    for name in ("classifier.cpp", "classifier.h"):
        shutil.copy(core.SKETCH_DIR / name, sketch / name)
    current = core.Model.load()
    core.write_header(sketch / "assistant_model.h", current.intents, current.responses, current.weights,
                      current.biases, current.scale, core.CONF_MARGIN, 0.5)
    binary = cpp_harness.build_parity(sketch, sketch)
    assert_identical(core.Model.load(sketch / "assistant_model.h"), binary, parity_inputs()[::3])


def test_max_input_constant_matches():
    header = (core.SKETCH_DIR / "classifier.h").read_text(encoding="utf-8")
    assert int(re.search(r"#define ASSISTANT_MAX_INPUT (\d+)", header).group(1)) == core.MAX_INPUT_BYTES
