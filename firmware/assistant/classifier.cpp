// Türkçe MCU Asistanı - sınıflandırma çekirdeği (Arduino'dan bağımsız).
// Python karşılığı: asistan_core.py. Kural kelime listeleri (LEX_*) yalnızca
// burada tanımlıdır; Python onları bu dosyadan okur.
#include "classifier.h"

#include <math.h>
#include <string.h>

#ifdef ARDUINO
#include <pgmspace.h>
#else
#ifndef PROGMEM
#define PROGMEM
#endif
#define pgm_read_byte(addr) (*reinterpret_cast<const uint8_t*>(addr))
#define pgm_read_word(addr) (*reinterpret_cast<const uint16_t*>(addr))
#define pgm_read_ptr(addr) (*reinterpret_cast<const void* const*>(addr))
#endif

#include "assistant_model.h"

static_assert(sizeof(ASSISTANT_WEIGHTS) == (size_t)ASSISTANT_CLASSES * ASSISTANT_BUCKETS,
              "ağırlık dizisinin boyu sınıf x kova olmalı");
static_assert(sizeof(ASSISTANT_WEIGHTS) <= 65536, "ağırlıklar 64 KB flash sınırını aşıyor");
static_assert(ASSISTANT_BUCKETS % 8 == 0, "kova sayısı 8'in katı olmalı");
static_assert(ASSISTANT_CLASSES >= 2 && ASSISTANT_CLASSES <= 32, "2..32 sınıf desteklenir");

// ---- Kural katmanı kelime listeleri (boşlukla ayrılmış, ASCII). ----
// Biçim: static const char LEX_AD[] PROGMEM = "..." "...";  (asistan_core.py ayrıştırır)
// Fiil kökleri: önce geçişli (yak/aç/söndür/kapat), sonra geçişsiz (yan/sön).
static const char LEX_ON_STEMS[] PROGMEM = "yak ac calistir";
static const char LEX_OFF_STEMS[] PROGMEM = "sondur kapat kapa";
static const char LEX_ON_INTR[] PROGMEM = "yan acil";
static const char LEX_OFF_INTR[] PROGMEM = "son kapan";
// Emir / rica / istek ekleri (boş ek = yalın emir, yalnız geçişli köklerde).
static const char LEX_CMD_SUF[] PROGMEM =
    "in un iniz unuz sana sene sanize senize sin sun sinlar sunlar iver uver iverin uverin "
    "ar er ir ur arsin irsin ursun arsiniz irsiniz ursunuz armisin ermisin irmisin urmusun "
    "abilir ebilir abilirsin ebilirsin abilirsiniz ebilirsiniz abilirim ebilirim "
    "abilirmisin ebilirmisin alim elim ayim eyim ilir ulur ilsin ulsun ip up "
    "r rsin rmisin yin yiniz yiver yalim yabilir yabilirsin";
static const char LEX_INTR_CMD_SUF[] PROGMEM = "sin sun sinlar sunlar ip up";
// Ad-fiil ekleri (olumsuz değildir): yakmak, yakmayı, söndürmesi...
static const char LEX_NOUN_SUF[] PROGMEM =
    "mak mek maya meye mayi meyi mana mene mani meni manin menin masi mesi masini mesini mami memi";
// Kesin olumsuz ekler: yakmayın, yanmasın, sönmesin...
static const char LEX_NEG_SUF[] PROGMEM =
    "mayin meyin mayiniz meyiniz masin mesin masinlar mesinler masana mesene mayalim meyelim";
// Belirsiz: "led yakma" (ad) ile "ledi yakma" (olumsuz emir) bağlama göre ayrılır.
static const char LEX_BARE_SUF[] PROGMEM = "ma me";
// Durum sözcükleri: yalnız yardımcı fiille birlikte ("açık kalsın", "aktif et").
static const char LEX_ON_STATE[] PROGMEM = "acik yanik aktif high";
static const char LEX_OFF_STATE[] PROGMEM = "kapali sonuk pasif deaktif low disi";
static const char LEX_DISI[] PROGMEM = "disi";
static const char LEX_DEVRE[] PROGMEM = "devre";
static const char LEX_HELP_POS[] PROGMEM =
    "olsun kalsin birak birakin yap yapin yapar yapsana yapabilir yapalim "
    "et edin eder etsene ol kal dursun al getir";
static const char LEX_HELP_NEG[] PROGMEM =
    "olmasin kalmasin birakma birakmayin yapma yapmayin etme etmeyin durmasin";
static const char LEX_NEGATORS[] PROGMEM = "istemiyorum istemiyoruz istemem istemiyom vazgec";
static const char LEX_GEREK[] PROGMEM = "gerek";
static const char LEX_GEREK_NEG[] PROGMEM = "yok kalmadi";
static const char LEX_NOT[] PROGMEM = "degil yerine";
static const char LEX_QTAG[] PROGMEM = "mi mu miydi muydu";
static const char LEX_AND[] PROGMEM = "ve veya";
static const char LEX_SAKIN[] PROGMEM = "sakin";
static const char LEX_ACC[] PROGMEM =
    "ledi ledimi ledini ledleri isigi isiklari isigimi lambayi lambalari lambami "
    "ampulu ampulleri bunu sunu onu";
static const char LEX_TRAILING[] PROGMEM = "lutfen sakin ha ya abi hemen tamam";
// LED/ışık göndergesi (ön ek). "led tv", "led ekran" sayılmaz.
static const char LEX_STRONG[] PROGMEM = "led isik isig lamba ampul aydinlat";
static const char LEX_WEAK[] PROGMEM = "gpio pin";
static const char LEX_LED[] PROGMEM = "led";
static const char LEX_DISPLAY[] PROGMEM = "tv televizyon ekran monitor panel";

// ---- PROGMEM liste yardımcıları ----

// w[0..n) kelimesi boşlukla ayrılmış PROGMEM listesinde var mı?
static bool in_list(const char* w, size_t n, const char* list) {
  if (n == 0) return false;
  size_t i = 0;
  for (;;) {
    size_t j = 0;
    bool same = true;
    char c = static_cast<char>(pgm_read_byte(list + i));
    while (c != ' ' && c != '\0') {
      if (j >= n || w[j] != c) same = false;
      ++j;
      c = static_cast<char>(pgm_read_byte(list + ++i));
    }
    if (same && j == n) return true;
    if (c == '\0') return false;
    ++i;
  }
}

static bool is_word(const char* w, const char* list) { return in_list(w, strlen(w), list); }

// *pos'tan başlayarak w'nin ön eki olan sıradaki liste kelimesinin boyu; yoksa 0.
static size_t next_prefix(const char* w, const char* list, size_t* pos) {
  size_t i = *pos;
  while (pgm_read_byte(list + i) != '\0') {
    size_t len = 0;
    bool same = true;
    char c = static_cast<char>(pgm_read_byte(list + i));
    while (c != ' ' && c != '\0') {
      if (same && w[len] != c) same = false;
      ++len;
      c = static_cast<char>(pgm_read_byte(list + ++i));
    }
    if (c == ' ') ++i;
    if (same) {
      *pos = i;
      return len;
    }
  }
  *pos = i;
  return 0;
}

static bool has_prefix(const char* w, const char* list) {
  size_t pos = 0;
  return next_prefix(w, list, &pos) != 0;
}

// ---- Normalizasyon ----

// İki baytlık UTF-8 dizisi: harf -> ASCII, -1 -> yok say, 0 -> tanınmıyor.
static int map_two_bytes(uint8_t a, uint8_t b) {
  if (a == 0xC3) {
    switch (b) {
      case 0x87: case 0xA7: return 'c';  // Ç ç
      case 0x96: case 0xB6: return 'o';  // Ö ö
      case 0x9C: case 0xBC: return 'u';  // Ü ü
      case 0x82: case 0xA2: return 'a';  // Â â
      case 0x8E: case 0xAE: return 'i';  // Î î
      case 0x9B: case 0xBB: return 'u';  // Û û
      default: return 0;
    }
  }
  if (a == 0xC4) {
    if (b == 0x9E || b == 0x9F) return 'g';  // Ğ ğ
    if (b == 0xB0 || b == 0xB1) return 'i';  // İ ı
  }
  if (a == 0xC5 && (b == 0x9E || b == 0x9F)) return 's';  // Ş ş
  if (a == 0xCC && b >= 0x80 && b <= 0xBF) return -1;     // U+0300-033F birleşen işaret
  if (a == 0xCD && b >= 0x80 && b <= 0xAF) return -1;     // U+0340-036F birleşen işaret
  if (a == 0xC2 && b == 0xB4) return -1;                  // ´
  return 0;
}

size_t assistant_utf8_prefix(const char* s, size_t len, size_t limit) {
  if (len <= limit) return len;
  size_t n = limit;
  while (n > 0 && limit - n < 3 && (static_cast<uint8_t>(s[n]) & 0xC0) == 0x80) --n;
  return n;
}

size_t assistant_normalize(const char* in, size_t len, char* out, size_t out_size) {
  if (out_size == 0) return 0;
  size_t n = 0;
  bool gap = false;
  for (size_t i = 0; i < len;) {
    const uint8_t c = static_cast<uint8_t>(in[i]);
    int m = 0;
    size_t used = 1;
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
      m = c;
    } else if (c >= 'A' && c <= 'Z') {
      m = c - 'A' + 'a';
    } else if (c == '\'' || c == '`') {
      m = -1;  // kesme işareti: "LED'i" -> "ledi"
    } else if (c >= 0x80) {
      if (i + 1 < len) {
        m = map_two_bytes(c, static_cast<uint8_t>(in[i + 1]));
        if (m != 0) used = 2;
      }
      if (m == 0 && c == 0xE2 && i + 2 < len && static_cast<uint8_t>(in[i + 1]) == 0x80) {
        const uint8_t d = static_cast<uint8_t>(in[i + 2]);
        if (d == 0x98 || d == 0x99) {  // ‘ ’
          m = -1;
          used = 3;
        }
      }
    }
    i += used;
    if (m < 0) continue;
    if (m == 0) {
      gap = true;
      continue;
    }
    if (gap && n > 0 && n + 1 < out_size) out[n++] = ' ';
    gap = false;
    if (n + 1 < out_size) out[n++] = static_cast<char>(m);
  }
  out[n] = '\0';
  return n;
}

// ---- Özellikler ve skorlar ----

static char s_text[ASSISTANT_MAX_INPUT + 1];
static uint8_t s_bits[ASSISTANT_BUCKETS / 8];

// "^" + text + "$" üzerindeki 2-4 gramların FNV-1a kovalarını işaretler.
static void extract_features(const char* text, size_t len) {
  memset(s_bits, 0, sizeof(s_bits));
  const size_t total = len + 2;
  for (size_t i = 0; i < total; ++i) {
    uint32_t h = 2166136261UL;
    for (size_t n = 1; n <= 4 && i + n <= total; ++n) {
      const size_t k = i + n - 1;
      const uint8_t ch = k == 0 ? '^' : (k == total - 1 ? '$' : static_cast<uint8_t>(text[k - 1]));
      h ^= ch;
      h *= 16777619UL;
      if (n >= 2) {
        const uint32_t b = h % ASSISTANT_BUCKETS;
        s_bits[b >> 3] |= static_cast<uint8_t>(1u << (b & 7));
      }
    }
  }
}

static void score_all(int32_t* scores) {
  for (int c = 0; c < ASSISTANT_CLASSES; ++c)
    scores[c] = static_cast<int16_t>(pgm_read_word(&ASSISTANT_BIASES[c]));
  for (size_t k = 0; k < sizeof(s_bits); ++k) {
    uint8_t byte = s_bits[k];
    while (byte) {
      const size_t idx = k * 8 + static_cast<size_t>(__builtin_ctz(byte));
      byte &= static_cast<uint8_t>(byte - 1);
      for (int c = 0; c < ASSISTANT_CLASSES; ++c)
        scores[c] += static_cast<int8_t>(pgm_read_byte(&ASSISTANT_WEIGHTS[c * ASSISTANT_BUCKETS + idx]));
    }
  }
}

// ---- Kural katmanı ----

static const size_t MAX_TOKENS = ASSISTANT_MAX_INPUT / 2 + 1;

enum : uint8_t { KIND_CMD, KIND_NOUN, KIND_NEG, KIND_BARE, KIND_STATE };

struct Mention {
  uint8_t pos;
  int8_t pol;   // +1: yak/aç, -1: söndür/kapat
  uint8_t kind;
  bool neg;
};

static bool match_group(const char* t, const char* stems, int8_t pol, bool transitive, Mention* m) {
  size_t pos = 0, len = 0;
  while ((len = next_prefix(t, stems, &pos)) != 0) {
    const char* suf = t + len;
    const size_t k = strlen(suf);
    uint8_t kind;
    if (transitive ? (k == 0 || in_list(suf, k, LEX_CMD_SUF)) : in_list(suf, k, LEX_INTR_CMD_SUF))
      kind = KIND_CMD;
    else if (in_list(suf, k, LEX_NOUN_SUF))
      kind = KIND_NOUN;
    else if (in_list(suf, k, LEX_NEG_SUF))
      kind = KIND_NEG;
    else if (in_list(suf, k, LEX_BARE_SUF))
      kind = KIND_BARE;
    else
      continue;
    m->pol = pol;
    m->kind = kind;
    m->neg = (kind == KIND_NEG);
    return true;
  }
  return false;
}

static bool match_verb(const char* t, Mention* m) {
  return match_group(t, LEX_ON_STEMS, 1, true, m) || match_group(t, LEX_OFF_STEMS, -1, true, m) ||
         match_group(t, LEX_ON_INTR, 1, false, m) || match_group(t, LEX_OFF_INTR, -1, false, m);
}

// 0: LED eylemi yok, 1: yak, -1: söndür, 2: çelişkili.
static int8_t led_polarity(const char* const* tok, size_t n) {
  static Mention m[MAX_TOKENS];
  size_t count = 0;

  for (size_t i = 0; i < n; ++i) {
    Mention x;
    if (match_verb(tok[i], &x)) {
      x.pos = static_cast<uint8_t>(i);
      m[count++] = x;
      continue;
    }
    int8_t pol = 0;
    if (is_word(tok[i], LEX_ON_STATE)) pol = 1;
    else if (is_word(tok[i], LEX_OFF_STATE)) pol = -1;
    if (pol == 0) continue;
    if (is_word(tok[i], LEX_DISI) && (i == 0 || !is_word(tok[i - 1], LEX_DEVRE))) continue;
    for (size_t h = i + 1; h < n && h < i + 3; ++h) {
      const bool neg = is_word(tok[h], LEX_HELP_NEG);
      if (neg || is_word(tok[h], LEX_HELP_POS)) {
        m[count++] = Mention{static_cast<uint8_t>(i), pol, KIND_STATE, neg};
        break;
      }
    }
  }

  // Yalın -ma/-me: olumsuz emir mi, ad-fiil mi?
  bool sakin = false;
  for (size_t i = 0; i < n; ++i)
    if (is_word(tok[i], LEX_SAKIN)) sakin = true;
  for (size_t a = 0; a < count; ++a) {
    if (m[a].kind != KIND_BARE) continue;
    const size_t p = m[a].pos;
    bool trailing = true;
    for (size_t i = p + 1; i < n; ++i)
      if (!is_word(tok[i], LEX_TRAILING)) trailing = false;
    bool accusative = false;
    for (size_t i = 0; i < p; ++i)
      if (is_word(tok[i], LEX_ACC)) accusative = true;
    bool clash = false;  // "kapatma, ışığı yak": karşıt bir emirle yan yana
    for (size_t b = 0; b < count; ++b) {
      if (m[b].kind != KIND_CMD || m[b].pol == m[a].pol) continue;
      const size_t q = m[b].pos;
      const size_t lo = p < q ? p : q, hi = p < q ? q : p;
      bool joined = false;
      for (size_t i = lo + 1; i < hi; ++i)
        if (is_word(tok[i], LEX_AND)) joined = true;
      if (!joined) clash = true;
    }
    m[a].neg = sakin || (accusative && trailing) || clash;
  }

  // "... istemiyorum", "... gerek yok": önceki eylemi tersine çevirir.
  for (size_t i = 0; i < n; ++i) {
    const bool negator = is_word(tok[i], LEX_NEGATORS) ||
                         (is_word(tok[i], LEX_GEREK) && i + 1 < n && is_word(tok[i + 1], LEX_GEREK_NEG));
    if (!negator) continue;
    for (size_t a = count; a-- > 0;) {
      if (m[a].pos < i) {
        m[a].neg = !m[a].neg;
        break;
      }
    }
  }

  // "X değil Y" / "X yerine Y": X düşer; ardından eylem yoksa X olumsuzlanır.
  int d = -1;
  for (size_t i = 0; i < n; ++i)
    if (is_word(tok[i], LEX_NOT) && !(i + 1 < n && is_word(tok[i + 1], LEX_QTAG))) d = static_cast<int>(i);
  if (d >= 0) {
    bool after = false;
    for (size_t a = 0; a < count; ++a)
      if (m[a].pos > d) after = true;
    if (after) {
      size_t k = 0;
      for (size_t a = 0; a < count; ++a)
        if (m[a].pos > d) m[k++] = m[a];
      count = k;
    } else {
      for (size_t a = count; a-- > 0;) {
        if (m[a].pos < d) {
          m[a].neg = !m[a].neg;
          break;
        }
      }
    }
  }

  bool on = false, off = false;
  for (size_t a = 0; a < count; ++a) {
    const int eff = m[a].neg ? -m[a].pol : m[a].pol;
    if (eff > 0) on = true;
    else off = true;
  }
  if (on && off) return 2;
  return on ? 1 : (off ? -1 : 0);
}

static void referents(const char* const* tok, size_t n, bool* strong, bool* weak) {
  *strong = false;
  *weak = false;
  for (size_t i = 0; i < n; ++i) {
    if (has_prefix(tok[i], LEX_STRONG)) {
      if (!(has_prefix(tok[i], LEX_LED) && i + 1 < n && has_prefix(tok[i + 1], LEX_DISPLAY))) *strong = true;
    } else if (has_prefix(tok[i], LEX_WEAK)) {
      *weak = true;
    }
  }
}

// Model kararı (ml, -1: reddedildi) ile LED kuralını birleştirir.
static int apply_rules(int ml, bool strong, bool weak, int8_t pol) {
  const bool is_led = ml == ASSISTANT_LED_ON || ml == ASSISTANT_LED_OFF;
  if (!strong && !weak) return is_led ? -1 : ml;  // ışık/LED geçmeyen cümleye LED yanıtı yok
  if (pol == 1 || pol == -1) {
    const bool guarded = ml >= 0 && ((ASSISTANT_PROTECTED_MASK >> ml) & 1u);  // güvenlik/sorun niyetleri
    if (is_led || (strong && !guarded)) return pol == 1 ? ASSISTANT_LED_ON : ASSISTANT_LED_OFF;
    return ml;
  }
  if (pol == 2 && is_led) return -1;  // çelişkili istek
  return ml;
}

// ---- Sınıflandırma ----

AssistantResult assistant_classify(const char* utf8, size_t len) {
  AssistantResult r;
  r.intent = -1;
  r.top_class = -1;
  r.best_score = 0;
  r.second_score = 0;
  r.confidence = 0.0;
  r.led_rule = 0;

  const size_t use = assistant_utf8_prefix(utf8, len, ASSISTANT_MAX_INPUT);
  r.truncated = use < len;
  const size_t n = assistant_normalize(utf8, use, s_text, sizeof(s_text));
  if (n == 0) return r;

  extract_features(s_text, n);
  int32_t scores[ASSISTANT_CLASSES];
  score_all(scores);

  int best = 0;
  int32_t first = INT32_MIN, second = INT32_MIN;
  for (int c = 0; c < ASSISTANT_CLASSES; ++c) {
    if (scores[c] > first) {
      second = first;
      first = scores[c];
      best = c;
    } else if (scores[c] > second) {
      second = scores[c];
    }
  }

  double confidence;
  if (ASSISTANT_CONF_KIND == 0) {
    confidence = static_cast<double>(first - second) * ASSISTANT_SCALE;
  } else {
    double total = 0.0;
    for (int c = 0; c < ASSISTANT_CLASSES; ++c)
      total += exp(static_cast<double>(scores[c] - first) * ASSISTANT_SCALE);
    confidence = 1.0 / total;
  }
  const int ml = (confidence >= ASSISTANT_THRESHOLD && best != ASSISTANT_UNKNOWN) ? best : -1;

  // Kelimelere ayır (s_text yerinde bölünür; özellikler çoktan çıkarıldı).
  static const char* tok[MAX_TOKENS];
  size_t count = 0;
  for (char* p = s_text; *p && count < MAX_TOKENS;) {
    tok[count++] = p;
    while (*p && *p != ' ') ++p;
    if (*p) *p++ = '\0';
  }
  bool strong, weak;
  referents(tok, count, &strong, &weak);
  const int8_t pol = (strong || weak) ? led_polarity(tok, count) : 0;
  int intent = apply_rules(ml, strong, weak, pol);
  if (intent == ASSISTANT_UNKNOWN) intent = -1;

  r.intent = static_cast<int16_t>(intent);
  r.top_class = static_cast<int16_t>(best);
  r.best_score = first;
  r.second_score = second;
  r.confidence = confidence;
  r.led_rule = pol;
  return r;
}

const char* assistant_intent_name(int intent) {
  if (intent < 0 || intent >= ASSISTANT_CLASSES) return nullptr;
  return static_cast<const char*>(pgm_read_ptr(&ASSISTANT_INTENTS[intent]));
}

const char* assistant_response(int intent) {
  if (intent < 0 || intent >= ASSISTANT_CLASSES) intent = ASSISTANT_UNKNOWN;
  return static_cast<const char*>(pgm_read_ptr(&ASSISTANT_RESPONSES[intent]));
}
