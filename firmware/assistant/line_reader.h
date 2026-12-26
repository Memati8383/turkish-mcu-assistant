#pragma once
// Seri porttan satır toplama: sabit tampon, CR / LF / CRLF, zaman aşımı,
// uzun girdide UTF-8 karakterini bölmeden kesme.
#include <stddef.h>
#include <stdint.h>

#include "classifier.h"

template <size_t N>
class LineReader {
 public:
  // Bir bayt ekler. Satır sonu geldiyse ve satır boş değilse true döner.
  bool push(char c, uint32_t now_ms) {
    if (c == '\n' || c == '\r') return length_ > 0;
    // N+1'inci bayt, sınırın bir UTF-8 karakterini bölüp bölmediğini anlamak için tutulur.
    if (length_ <= N) buffer_[length_++] = c;
    last_ms_ = now_ms;
    return false;
  }

  // Satır sonu gelmeden timeout_ms boyunca bayt gelmediyse satır işlenmelidir.
  bool expired(uint32_t now_ms, uint32_t timeout_ms) const {
    return length_ > 0 && static_cast<uint32_t>(now_ms - last_ms_) >= timeout_ms;
  }

  const char* text() const { return buffer_; }
  size_t length() const { return assistant_utf8_prefix(buffer_, length_, N); }
  bool truncated() const { return length_ > N; }
  void clear() { length_ = 0; }

 private:
  char buffer_[N + 1];
  size_t length_ = 0;
  uint32_t last_ms_ = 0;
};
