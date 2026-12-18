// src/models/nemochonk/pretok_test.cpp - the tekken pre-tokenizer against the regex's documented behaviors:
// the cases verified against Python's re module with the ASCII projection of the classes (no GPU).
#include "models/nemochonk/adapter.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::nemochonk;

namespace {

int failures = 0;

std::vector<std::string> pieces(const std::string& text) {
    std::vector<size_t> ends;
    pretok_tekken(text.data(), text.size(), ends);
    std::vector<std::string> out;
    size_t begin = 0;
    for (const size_t end : ends) {
        out.push_back(text.substr(begin, end - begin));
        begin = end;
    }
    return out;
}

void check(const std::string& text, std::initializer_list<const char*> want) {
    const std::vector<std::string> got = pieces(text);
    const std::vector<std::string> w(want.begin(), want.end());
    if (got == w) return;
    std::string g, x;
    for (const std::string& p : got) g += (g.empty() ? "" : "|") + p;
    for (const std::string& p : w) x += (x.empty() ? "" : "|") + p;
    std::printf("FAIL: '%s' -> [%s], want [%s]\n", text.c_str(), g.c_str(), x.c_str());
    ++failures;
}

}  // namespace

int main() {
    // the behaviors verified against Python's re with the ASCII projection of the classes
    check("   x", {"  ", " x"});
    check("  \nx", {"  \n", "x"});
    check(" \n x", {" \n", " x"});
    check("aB", {"a", "B"});
    check("ABCd", {"ABCd"});
    check("ABc", {"ABc"});
    check("hello world", {"hello", " world"});
    check("x  ", {"x", "  "});
    check("1234567", {"1", "234", "567"});
    check("a1", {"a", "1"});
    check("1a", {"1", "a"});
    check("!/\n!", {"!/\n", "!"});
    check("foo!bar", {"foo", "!bar"});
    check("\t\tHello", {"\t", "\tHello"});
    check("\n\n\n", {"\n\n\n"});
    check(" \n", {" \n"});
    check("\r\n\r\n ", {"\r\n\r\n", " "});
    check("don't", {"don", "'t"});
    // more of the contract: digits attach no prefix, punctuation runs carry their trailing newlines,
    // a tab before digits stands alone, the empty text produces no pieces
    check(" 123", {" ", "123"});
    check("12 34", {"12", " ", "34"});
    check("", {});
    check("Hello, World!", {"Hello", ",", " World", "!"});
    check("3.14", {"3", ".", "14"});
    check("a\tb", {"a", "\tb"});
    // UTF-8 letters hold their multi-byte pieces whole: "héllo" is one word, "Äpfel" an uppercase-led one
    check("h\xc3\xa9llo", {"h\xc3\xa9llo"});
    check("\xc3\x84pfel", {"\xc3\x84pfel"});
    check("CAF\xc3\x89", {"CAF\xc3\x89"});
    // a combining mark is a word character: it continues the piece it follows
    check("e\xcc\x81x", {"e\xcc\x81x"});

    if (failures == 0) std::printf("nemochonk pretok test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
