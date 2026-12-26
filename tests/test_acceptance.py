"""Kabul kriterleri: veri/test.json, nicemlenmiş model, cihaz eşiği."""
import pytest

import asistan_core as core
import degerlendir
import json


@pytest.fixture(scope="module")
def test_result(model):
    return degerlendir.evaluate(model, core.DATA_DIR / "test.json")


@pytest.mark.parametrize("index", range(4), ids=["dogru", "yanlis", "kapsam_disi", "led_zit"])
def test_acceptance_criterion(test_result, index):
    metrics, errors = test_result
    name, value, target, passed = degerlendir.criteria(metrics)[index]
    print(f"{name}: {value} (hedef {target})")
    assert passed, f"{name}: {value}, hedef {target}\n{metrics.report()}\nörnek hatalar: {errors[:15]}"


def test_reported_problem_sentences(model):
    data = json.loads((core.DATA_DIR / "mevcut_testler.json").read_text(encoding="utf-8"))
    wrong = [(s, gold, model.predict(s)) for s, gold in data["hata_ornekleri"] if model.predict(s) != gold]
    assert not wrong, wrong


def test_every_original_dataset_sentence_is_answered_correctly(model):
    original = json.loads(core.INTENTS_FILE.read_text(encoding="utf-8"))
    wrong = []
    for item in original:
        gold = core.UNKNOWN_LABEL if item["intent"] == core.UNKNOWN_INTENT else item["intent"]
        wrong += [(s, gold, model.predict(s)) for s in item["examples"] if model.predict(s) != gold]
    assert not wrong, wrong
