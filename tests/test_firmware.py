"""Gerçek assistant.ino (Arduino taklidiyle): satır sonu, zaman aşımı, uzun girdi."""
import asistan_core as core
import cpp_harness


def parse(output: str):
    lines = output.split("\n")
    intents = [line[len("Niyet: "):] for line in lines if line.startswith("Niyet: ")]
    answers = [line[len("Asistan: "):] for line in lines if line.startswith("Asistan: ")]
    warnings = [line for line in lines if line.startswith("Uyarı")]
    return intents, answers, warnings


def run(binary, *events):
    return parse(cpp_harness.run_ino(binary, [(wait, text.encode()) for wait, text in events]))


def test_lf_cr_and_crlf_each_give_exactly_one_answer(ino_binary):
    for ending in ("\n", "\r", "\r\n"):
        intents, _, _ = run(ino_binary, (10, "merhabalar" + ending))
        assert intents == ["selamlama"], repr(ending)


def test_without_line_ending_the_message_is_processed_after_a_timeout(ino_binary):
    intents, _, _ = run(ino_binary, (10, "ledi aç"))
    assert intents == ["led_yakma"]


def test_pause_shorter_than_timeout_does_not_split_the_line(ino_binary):
    intents, _, _ = run(ino_binary, (10, "ledi "), (600, "kapat\n"))
    assert intents == ["led_sondurme"]


def test_pause_longer_than_timeout_splits(ino_binary):
    intents, _, _ = run(ino_binary, (10, "merhabalar"), (1500, "güle güle git\n"))
    assert intents == ["selamlama", "veda"]


def test_empty_lines_are_ignored(ino_binary):
    assert run(ino_binary, (10, "\n\r\n\n\r")) == ([], [], [])


def test_long_line_warns_and_is_cut_on_a_character_boundary(ino_binary):
    intents, _, warnings = run(ino_binary, (10, "a" * 191 + "ş ledi yak\n"), (10, "merhabalar\n"))
    assert warnings == ["Uyarı: mesaj çok uzun; yalnızca ilk 191 bayt işlendi."]
    assert intents == [core.UNKNOWN_LABEL, "selamlama"]  # kalan kısım ayrı mesaj olmaz


def test_unknown_reply_comes_from_the_single_source(ino_binary):
    _, responses = core.load_intents()
    intents, answers, _ = run(ino_binary, (10, "bitcoin alayım mı\n"))
    assert intents == [core.UNKNOWN_LABEL]
    assert answers == [responses[core.load_intents()[0].index(core.UNKNOWN_INTENT)]]


def test_whole_test_set_through_the_sketch_matches_python(ino_binary, model):
    sentences = [s for s, _ in core.load_sentences(core.DATA_DIR / "test.json")]
    intents, answers, _ = run(ino_binary, *[(10, s + "\n") for s in sentences])
    results = [model.classify(s) for s in sentences]
    assert intents == [model.label(r) for r in results]
    assert answers == [model.response(r) for r in results]
