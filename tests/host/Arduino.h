#pragma once
// assistant.ino'yu bilgisayarda derleyip sınamak için asgari Arduino taklidi.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <deque>

class __FlashStringHelper;
#define F(literal) (reinterpret_cast<const __FlashStringHelper*>(literal))

extern uint32_t g_millis;
inline uint32_t millis() { return g_millis; }
inline void delay(uint32_t ms) { g_millis += ms; }

struct MockSerial {
  std::deque<unsigned char> input;
  void begin(unsigned long) {}
  int available() { return static_cast<int>(input.size()); }
  int read() {
    if (input.empty()) return -1;
    const unsigned char c = input.front();
    input.pop_front();
    return c;
  }
  void print(const __FlashStringHelper* s) { fputs(reinterpret_cast<const char*>(s), stdout); }
  void print(unsigned value) { printf("%u", value); }
  void println() { fputs("\n", stdout); }
  void println(const __FlashStringHelper* s) {
    print(s);
    println();
  }
};
extern MockSerial Serial;
