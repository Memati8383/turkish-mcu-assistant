"""tahmin.py sözleşmesi: her girdi satırına tek satır, yalnız niyet adı ya da 'bilinmiyor'."""
import subprocess
import sys

import asistan_core as core


def run(payload: bytes) -> list[str]:
    done = subprocess.run([sys.executable, str(core.ROOT / "tahmin.py")], input=payload,
                          capture_output=True, check=True, cwd=core.ROOT)
    assert done.stderr == b""
    return done.stdout.decode("ascii").split("\n")[:-1]


def test_one_output_line_per_input_line(model):
    lines = ["merhabalar", "", "!!!", "ledi aç", "a" * 5000, "bitcoin alayım mı", "gpio nedir", "   "]
    output = run(("\ufeff" + "\r\n".join(lines) + "\r\n").encode())
    assert output == [model.predict(line) for line in lines]
    assert all(o == core.UNKNOWN_LABEL or o in model.intents for o in output)


def test_last_line_without_newline_and_invalid_utf8():
    assert run(b"merhabalar\n\xff\xfe\x00") == ["selamlama", core.UNKNOWN_LABEL]


def test_empty_input_gives_no_output():
    assert run(b"") == []
