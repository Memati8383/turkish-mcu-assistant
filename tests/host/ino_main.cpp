// Gerçek assistant.ino'yu olay listesiyle sürer.
// stdin: "<bekleme_ms> <onaltılık baytlar | ->" satırları. Saat 10 ms adımlarla ilerler.
#include <stdio.h>

#include "Arduino.h"

uint32_t g_millis = 0;
MockSerial Serial;

#include "assistant.ino"

static void run_for(unsigned long ms) {
  for (unsigned long t = 0; t < ms; t += 10) {
    g_millis += 10;
    loop();
  }
}

static int hexval(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

int main() {
  setup();
  unsigned long wait_ms = 0;
  static char hex[65536];
  while (scanf("%lu %65535s", &wait_ms, hex) == 2) {
    run_for(wait_ms);
    for (size_t i = 0; hex[i] != '-' && hex[i] && hex[i + 1]; i += 2)
      Serial.input.push_back(static_cast<unsigned char>(hexval(hex[i]) * 16 + hexval(hex[i + 1])));
    loop();
  }
  run_for(5000);
  return 0;
}
