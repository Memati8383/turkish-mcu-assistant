#pragma once
// Türkçe MCU Asistanı - Arduino'dan bağımsız sınıflandırma çekirdeği.
// Python karşılığı asistan_core.py'dir; birebirliği tests/test_parity.py denetler.
#include <stddef.h>
#include <stdint.h>

// Tek mesajda işlenen en fazla UTF-8 baytı (asistan_core.MAX_INPUT_BYTES ile aynı).
#define ASSISTANT_MAX_INPUT 192

struct AssistantResult {
  int16_t intent;        // yanıtlanacak niyet; tanınmadıysa -1
  int16_t top_class;     // modelin en yüksek skorlu sınıfı; boş girdide -1
  int32_t best_score;    // nicemlenmiş (int) en yüksek skor
  int32_t second_score;  // ikinci skor
  double confidence;     // marj (logit) veya softmax olasılığı
  int8_t led_rule;       // 0: yok, 1: yak, -1: söndür, 2: çelişkili
  bool truncated;        // girdi ASSISTANT_MAX_INPUT'tan uzundu
};

// s[0..len) içinden, UTF-8 karakterini bölmeden en fazla limit baytlık ön ekin boyu.
size_t assistant_utf8_prefix(const char* s, size_t len, size_t limit);

// Türkçe harfleri ASCII'ye indirger, küçültür, noktalamayı boşluk yapar.
// out en az len + 1 bayt olmalı. Yazılan uzunluğu döndürür.
size_t assistant_normalize(const char* in, size_t len, char* out, size_t out_size);

// Yeniden girişli değildir (statik tampon kullanır); yalnızca loop()'tan çağırın.
AssistantResult assistant_classify(const char* utf8, size_t len);

// Dönen işaretçiler PROGMEM'dedir: Arduino'da __FlashStringHelper* olarak yazdırın.
const char* assistant_intent_name(int intent);  // intent < 0: nullptr
const char* assistant_response(int intent);     // intent < 0: "tanıyamadım" yanıtı
