"""Fiil / olumsuzluk kural katmanı."""
import itertools

import pytest

import asistan_core as core

POLARITY = {
    1: ["ledi aç", "ışığı aç", "led söndürme değil yakma", "kapatma, ışığı yak", "led yakma", "esp32 led yakma",
        "ledi söndürme", "led sönmesin", "led açık kalsın", "ledi açıp bırak", "kapalı olan ledi yak",
        "lambayi acabilir misin", "ışığı açar mısın", "ledi high yap", "ledi aktif et", "ışığı sakın kapatma",
        "ledi kapatma aç", "ışık yansın", "yakar mısın şu ledi", "ledi yakmayı unutma", "ledi kapatma",
        "lambaları yaksana", "kapalı kalmasın ışık", "ampulü yakıver", "söndürme, ledi yak"],
    -1: ["led yakma değil söndürme", "led yakma, söndür", "yakma değil, ışığı kapat", "sakın ledi yakma",
         "ledi yakma", "gpio led söndürme", "ledi söndürme nasıl yapılır", "ışık yanmasın",
         "led açık kalmasın", "açık kalmasın şu ışık", "ışığı açık bırakma", "ledi yakmak istemiyorum",
         "ledi yakmak yerine söndür", "açık ledi kapat", "led'i kapatmak istiyorum", "ledi kapatmayı unutma",
         "ışıkları kapatır mısın", "ledi yakma sadece söndür", "açma kapat ledi", "led kapalı olsun",
         "ledi low yap", "ledi pasif yap", "ledi devre dışı bırak", "lamba sönsün", "ledi yakmanı istemiyorum",
         "ledi yakmana gerek yok", "ledi açma", "ışığı yakmayın", "led yanmasın artık"],
    2: ["led yanıp sönsün", "ledi aç kapa", "ledi kapat ve yak", "led yakma söndürme kodu", "ledi yakıp söndür"],
    0: ["ledi açıklar mısın", "led yanmıyor", "led neden yanmıyor", "led yaklaşık kaç volt", "led ışık açısı",
        "ledin rengi ne", "ledli ekran"],
}


@pytest.mark.parametrize("sentence,expected", [(s, p) for p, group in POLARITY.items() for s in group])
def test_polarity(sentence, expected):
    assert core.led_polarity(core.normalize(sentence).split()) == expected


# Üretilmiş ızgara: nesne x eylem biçimi, tam karar hattıyla (model + kurallar).
OBJECTS = [("ledi", "led"), ("ışığı", "ışık"), ("lambayı", "lamba"), ("ampulü", "ampul"), ("led'i", "led")]
ON = ["yak", "aç", "yakar mısın", "açar mısın", "yakabilir misin", "açsana", "yaksana", "yakın", "açın",
      "yakıver", "açalım", "çalıştır", "yakar mısınız lütfen"]
OFF = ["söndür", "kapat", "söndürür müsün", "kapatır mısın", "kapatabilir misin", "söndürsene", "kapatsana",
       "kapatın", "söndürüver", "kapatalım", "kapatıver", "söndürür müsünüz lütfen"]


def grid():
    for (acc, nom), (verb, label) in itertools.product(
            OBJECTS, [(v, core.LED_ON_INTENT) for v in ON] + [(v, core.LED_OFF_INTENT) for v in OFF]):
        yield f"{acc} {verb}", label
        yield f"lütfen {acc} {verb}", label
    for acc, nom in OBJECTS:
        for sentence, label in [
            (f"{nom} yakma değil söndürme", "off"), (f"{nom} söndürme değil yakma", "on"),
            (f"{acc} yakma, söndür", "off"), (f"{acc} söndürme, yak", "on"),
            (f"sakın {acc} yakma", "off"), (f"sakın {acc} söndürme", "on"),
            (f"{nom} yansın", "on"), (f"{nom} sönsün", "off"), (f"{nom} yanmasın", "off"), (f"{nom} sönmesin", "on"),
        ]:
            yield sentence, core.LED_ON_INTENT if label == "on" else core.LED_OFF_INTENT


def test_generated_led_grid_has_no_wrong_or_opposite_action(model):
    cases = list(grid())
    predictions = [(sentence, gold, model.predict(sentence)) for sentence, gold in cases]
    opposite = [p for p in predictions if {p[1], p[2]} == {core.LED_ON_INTENT, core.LED_OFF_INTENT}]
    wrong = [p for p in predictions if p[1] != p[2]]
    assert len(cases) >= 300
    assert not opposite, f"{len(opposite)} zıt eylem: {opposite[:5]}"
    assert not wrong, f"{len(wrong)}/{len(cases)} yanlış: {wrong[:5]}"


NO_LIGHT = ["televizyonu kapat", "klimayı aç", "kapıyı kilitle", "müziği aç", "fanı çalıştır", "pencereyi kapat",
            "bilgisayarı kapat", "radyoyu aç", "kombiyi kapat", "şunu söndür"]


@pytest.mark.parametrize("sentence", NO_LIGHT)
def test_no_led_answer_without_a_light_or_led(model, sentence):
    assert model.predict(sentence) not in (core.LED_ON_INTENT, core.LED_OFF_INTENT)
