// Python <-> C++ birebirlik testi sürücüsü.
// stdin: satır başına bir girdinin onaltılık kodlaması. stdout: sekmeyle ayrılmış sonuç.
#include <stdio.h>

#include <string>

#include "classifier.h"

static int hexval(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

int main() {
  std::string line;
  int ch;
  while ((ch = getchar()) != EOF) {
    if (ch != '\n') {
      line += static_cast<char>(ch);
      continue;
    }
    std::string input;
    for (size_t i = 0; i + 1 < line.size(); i += 2)
      input += static_cast<char>(hexval(line[i]) * 16 + hexval(line[i + 1]));
    const AssistantResult r = assistant_classify(input.data(), input.size());
    char norm[ASSISTANT_MAX_INPUT + 1];
    const size_t use = assistant_utf8_prefix(input.data(), input.size(), ASSISTANT_MAX_INPUT);
    assistant_normalize(input.data(), use, norm, sizeof(norm));
    printf("%d\t%d\t%d\t%d\t%.17g\t%d\t%d\t%s\n", r.intent, r.top_class, r.best_score, r.second_score,
           r.confidence, r.led_rule, r.truncated ? 1 : 0, norm);
    line.clear();
  }
  return 0;
}
