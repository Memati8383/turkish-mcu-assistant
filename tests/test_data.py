import hashlib

import asistan_core as core
import veri_kontrol


def test_test_set_is_frozen():
    expected = (core.DATA_DIR / "test.sha256").read_text().split()[0]
    data = (core.DATA_DIR / "test.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == expected, "veri/test.json değiştirilmiş"


def test_no_leakage_and_minimum_counts():
    problems, _ = veri_kontrol.check()
    assert not problems, "\n".join(problems[:30])
