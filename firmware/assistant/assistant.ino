// Türkçe MCU Asistanı (ESP32 / ESP8266): yalnızca seri giriş/çıkış.
// Sınıflandırma classifier.cpp'de, satır toplama line_reader.h'dedir.
#include <Arduino.h>

#include "classifier.h"
#include "line_reader.h"

// Satır sonu gelmezse (Serial Monitor "No line ending") son bayttan bu kadar sonra işlenir.
static const uint32_t LINE_TIMEOUT_MS = 1000;

static LineReader<ASSISTANT_MAX_INPUT> inputLine;

static void printFlash(const char* text) {
  Serial.print(reinterpret_cast<const __FlashStringHelper*>(text));
}

static void answer() {
  if (inputLine.truncated()) {
    Serial.print(F("Uyarı: mesaj çok uzun; yalnızca ilk "));
    Serial.print(static_cast<unsigned>(inputLine.length()));
    Serial.println(F(" bayt işlendi."));
  }
  const AssistantResult result = assistant_classify(inputLine.text(), inputLine.length());
  Serial.print(F("Niyet: "));
  if (result.intent < 0) {
    Serial.print(F("bilinmiyor"));
  } else {
    printFlash(assistant_intent_name(result.intent));
  }
  Serial.println();
  Serial.print(F("Asistan: "));
  printFlash(assistant_response(result.intent));
  Serial.println();
  inputLine.clear();
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println();
  Serial.println(F("Türkçe MCU Asistanı hazır."));
  Serial.println(F("Mesajını yazıp gönder (115200 baud)."));
}

void loop() {
  while (Serial.available() > 0) {
    if (inputLine.push(static_cast<char>(Serial.read()), millis())) answer();
  }
  if (inputLine.expired(millis(), LINE_TIMEOUT_MS)) answer();
}
