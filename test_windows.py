"""Bilgisayarda etkileşimli deneme (cihazla aynı model, eşik ve kurallar).

    python test_windows.py
"""
import asistan_core as core


def main() -> None:
    model = core.Model.load()
    print("Türkçe MCU Asistanı - Bilgisayar Testi")
    print("Çıkmak için exit yaz.\n")
    while True:
        try:
            question = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit", "çıkış"):
            break
        if not question:
            continue
        result = model.classify(question)
        if result.truncated:
            print(f"Uyarı: yalnızca ilk {core.MAX_INPUT_BYTES} bayt işlendi.")
        if result.intent >= 0:
            print("Niyet:", model.label(result))
        print("Asistan:", model.response(result), "\n")


if __name__ == "__main__":
    main()
