#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <string>

#include "german.h"

namespace {

// UTF-8 constants:
//   ʁ = U+0281 (\xCA\x81)
//   ɾ = U+027E (\xC9\xBE)
//   ː = U+02D0 (\xCB\x90)
constexpr const char* kDictTsv =
    "Regina\tʁeˈɡiːna\n"
    "Kraft\tˈkʁaft\n"
    "barock\tbaˈʁɔk\n"
    "Verein\tfəˈʁaɪ̯n\n"
    "Büro\tbyˈʁoː\n"
    "zurück\ttsuˈʁʏk\n"
    "uralt\tˈʊʁˌalt\n"
    "wäre\tˈvɛːʁə\n"
    "Haare\tˈhaːʁə\n"
    "Anderem\tˈʔandɛʁəm\n"
    "Floris\tˈflɔʁɪs\n"
    "Mauer\tˈmaʊ̯ʁə\n"
    "Zwerge\tˈt͡svɛʁɡə\n"
    "Wärter\tˈvɛʁtɐ\n"
    "Gärten\tˈɡɛʁtn̩\n"
    "Jahr\tjaːʁ\n"
    "Augsburg\tˈaʊ̯ksbʊʁk\n"
    "rot\tˈʁoːt\n"
    "das\tdas\n";

}  // namespace

TEST_CASE("german rhotic: onset and cluster positions keep ʁ") {
  moonshine_tts::GermanRuleG2p g{std::string(kDictTsv)};
  CHECK(g.word_to_ipa("Regina") == "ʁeɡˈiːna");
  CHECK(g.word_to_ipa("Kraft") == "kʁˈaft");
  CHECK(g.word_to_ipa("rot") == "ʁˈoːt");

  moonshine_tts::GermanRuleG2p::Options no_vocoder_stress;
  no_vocoder_stress.vocoder_stress = false;
  moonshine_tts::GermanRuleG2p g_lex{std::string(kDictTsv), no_vocoder_stress};
  CHECK(g_lex.word_to_ipa("Regina") == "ʁeˈɡiːna");
  CHECK(g_lex.word_to_ipa("Kraft") == "ˈkʁaft");
  CHECK(g_lex.word_to_ipa("rot") == "ˈʁoːt");
}

TEST_CASE("german rhotic: intervocalic ʁ maps to r even across stress marks") {
  moonshine_tts::GermanRuleG2p g{std::string(kDictTsv)};
  CHECK(g.word_to_ipa("wäre") == "vˈɛːrə");
  CHECK(g.word_to_ipa("Haare") == "hˈaːrə");
  CHECK(g.word_to_ipa("Anderem") == "ʔˈandɛrəm");
  CHECK(g.word_to_ipa("Floris") == "flˈɔrɪs");
  CHECK(g.word_to_ipa("Mauer") == "mˈaʊ̯rə");
  CHECK(g.word_to_ipa("barock") == "barˈɔk");
  CHECK(g.word_to_ipa("Verein") == "fərˈaɪ̯n");
  CHECK(g.word_to_ipa("Büro") == "byrˈoː");
  CHECK(g.word_to_ipa("zurück") == "tsurˈʏk");
  CHECK(g.word_to_ipa("uralt") == "ˈʊrˌalt");

  moonshine_tts::GermanRuleG2p::Options no_vocoder_stress;
  no_vocoder_stress.vocoder_stress = false;
  moonshine_tts::GermanRuleG2p g_lex{std::string(kDictTsv), no_vocoder_stress};
  CHECK(g_lex.word_to_ipa("barock") == "baˈrɔk");
  CHECK(g_lex.word_to_ipa("Verein") == "fəˈraɪ̯n");
  CHECK(g_lex.word_to_ipa("Büro") == "byˈroː");
  CHECK(g_lex.word_to_ipa("zurück") == "tsuˈrʏk");
  CHECK(g_lex.word_to_ipa("uralt") == "ˈʊrˌalt");
}

TEST_CASE("german rhotic: pre-consonantal and word-final ʁ map to ɾ") {
  moonshine_tts::GermanRuleG2p g{std::string(kDictTsv)};
  CHECK(g.word_to_ipa("Zwerge") == "tsvˈɛɾɡə");
  CHECK(g.word_to_ipa("Wärter") == "vˈɛɾtɐ");
  CHECK(g.word_to_ipa("Gärten") == "ɡˈɛɾtn̩");
  CHECK(g.word_to_ipa("Jahr") == "jaːɾ");
  CHECK(g.word_to_ipa("Augsburg") == "ˈaʊ̯ksbʊɾk");
}

TEST_CASE("german rhotic: applied when with_stress is false") {
  moonshine_tts::GermanRuleG2p::Options opts;
  opts.with_stress = false;
  moonshine_tts::GermanRuleG2p g{std::string(kDictTsv), opts};
  CHECK(g.word_to_ipa("Regina") == "ʁeɡiːna");
  CHECK(g.word_to_ipa("wäre") == "vɛːrə");
  CHECK(g.word_to_ipa("Zwerge") == "tsvɛɾɡə");
  CHECK(g.word_to_ipa("Jahr") == "jaːɾ");
}

TEST_CASE("german rhotic: sentence text_to_ipa preserves word boundaries") {
  moonshine_tts::GermanRuleG2p g{std::string(kDictTsv)};
  CHECK(g.text_to_ipa("das rot, Jahr.") == "das ʁˈoːt, jaːɾ.");
}

TEST_CASE("german rhotic: OOV rules get positional mapping") {
  moonshine_tts::GermanRuleG2p g{std::string("dummy\td\n")};
  const std::string onset = g.word_to_ipa("rot");
  const std::string intervocalic = g.word_to_ipa("fahre");
  const std::string coda = g.word_to_ipa("bar");
  CHECK(onset.find("ʁ") != std::string::npos);
  CHECK(onset.find("ɾ") == std::string::npos);
  CHECK(intervocalic.find('r') != std::string::npos);
  CHECK(intervocalic.find("ʁ") == std::string::npos);
  CHECK(coda.find("ɾ") != std::string::npos);
  CHECK(coda.find("ʁ") == std::string::npos);
}
