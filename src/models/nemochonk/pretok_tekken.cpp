// src/models/nemochonk/pretok_tekken.cpp - the tekken (Mistral v15) pre-tokenizer, by hand after the regex of the
// pack's tokenizer/specials.json, without backtracking:
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+     (1: words ending lowercase-ish)
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*   (2: uppercase-led words)
//   | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))                                         (3: digits grouped right-aligned by 3)
//   | \p{N}{1,2}                                                                   (4: digits fallback)
//   |  ?[^\s\p{L}\p{N}]+[\r\n/]*                                                    (5: punctuation, optional leading space)
//   | \s*[\r\n]+                                                                   (6: newline runs)
//   | \s+(?!\S)                                                                    (7: whitespace before whitespace or end)
//   | \s+                                                                          (8: other whitespace)
//
// The letter classes need the Lu/Ll/Lt/Lm/Lo subcategories the shared flags table does not split; they come from
// unicode_case_ranges.hpp (generated).  The branches are ordered, each match is maximal-munch within its branch,
// and the tricky bits are verified against Python's regex behavior:
//   - branch 1's U*L+ backtracks over intersection letters (Lm/Lo/M): "xB" with x a modifier letter matches "x"
//     alone, exactly as the regex does - the split point is the LARGEST s at or before the maximal uppercase prefix
//     whose character is in the lowercase-ish class.
//   - the digits are right-aligned groups of 3: "1234567" -> "1" "234" "567".
//   - branch 7 matches a whitespace run shortened by one character when more text follows: "   x" -> "  " + " x"
//     (the single remaining space then attaches to the word as its branch-1 prefix).
//   - a word's prefix is any one character that is not \r, \n, a letter or a digit - punctuation, space, tab alike:
//     "foo!bar" -> "foo" "!bar"; "don't" -> "don" "'t".
#include "models/nemochonk/adapter.hpp"

#include "unicode_flags.hpp"
#include "models/nemochonk/unicode_case_ranges.hpp"

namespace basalt::models::nemochonk {

namespace {

using program::tokenizer::cpt_flag_table;
using program::tokenizer::decode_cp;
using program::tokenizer::kAsciiFlags;
using program::tokenizer::kLetter;
using program::tokenizer::kNumber;
using program::tokenizer::kWhitespace;

struct Cp {
    uint32_t cp = 0;
    size_t len = 1;
    uint16_t flags = 0;   // the coarse shared flags: kLetter/kNumber/kWhitespace/...
    uint8_t uc = 0;       // the ucase bits: kUClassU/kUClassL membership of the letter classes
};

Cp at(const uint8_t* s, size_t size, size_t i, const uint16_t* table) {
    Cp c;
    if (i >= size) return c;
    c.cp = decode_cp(s, size, i, c.len);
    c.flags = c.cp < 0x80 ? kAsciiFlags[c.cp] : (c.cp <= 0x10FFFFu ? table[c.cp] : 0);
    c.uc = ucase_bits(c.cp);
    return c;
}

bool is_break(uint32_t cp) { return cp == '\r' || cp == '\n'; }

}  // namespace

void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    // the decoded characters of one word run, reused across the pieces of one text
    struct WordCp {
        size_t pos;
        uint8_t bits;
        size_t len;
    };
    thread_local std::vector<WordCp> scratch;
    size_t i = 0;
    while (i < size) {
        const Cp c0 = at(s, size, i, table);
        const bool letter0 = (c0.flags & kLetter) != 0 || c0.uc != 0;
        const bool number0 = (c0.flags & kNumber) != 0;
        const bool space0 = (c0.flags & kWhitespace) != 0;

        // branches 1+2: the words, an optional one-character prefix before them
        if (letter0 || (!is_break(c0.cp) && !letter0 && !number0 && i + c0.len < size)) {
            size_t k = i;
            if (!letter0) k = i + c0.len;   // the prefix character; the word must begin behind it
            const Cp cw = at(s, size, k, table);
            const bool letterw = (cw.flags & kLetter) != 0 || cw.uc != 0;
            if (letterw) {
                // the maximal letter+mark run from k, decoded once into scratch that grows for a long run
                scratch.clear();
                size_t p = k;
                while (p < size) {
                    const Cp c = at(s, size, p, table);
                    if (c.uc == 0 && (c.flags & kLetter) == 0) break;
                    scratch.push_back({p, c.uc, c.len});
                    p += c.len;
                }
                const int n = (int) scratch.size();
                // the maximal U-class prefix length u_len, then the largest split s <= u_len with an L-class char
                int u_len = 0;
                while (u_len < n && (scratch[(size_t) u_len].bits & kUClassU)) ++u_len;
                int split = -1;
                for (int t = u_len < n ? u_len : n - 1; t >= 0; --t) {
                    if (scratch[(size_t) t].bits & kUClassL) {
                        split = t;
                        break;
                    }
                }
                size_t word_end = 0;
                if (split >= 0) {
                    // branch 1: L+ from the split, greedily over L-class characters
                    int e = split;
                    while (e < n && (scratch[(size_t) e].bits & kUClassL)) ++e;
                    word_end = scratch[(size_t) e - 1].pos + scratch[(size_t) e - 1].len;
                } else if (u_len > 0) {
                    // branch 2: U+ then L* - with no L-class character before the end of the prefix this is the
                    // uppercase-led word, ending where the L-class tail (if any) ends
                    int e = u_len;
                    while (e < n && (scratch[(size_t) e].bits & kUClassL)) ++e;
                    word_end = scratch[(size_t) e - 1].pos + scratch[(size_t) e - 1].len;
                }
                if (word_end > k) {
                    ends.push_back(word_end);
                    i = word_end;
                    continue;
                }
                // the word branches failed: a lone prefix character is for the later branches
            }
        }

        // branches 3+4: the digits, right-aligned groups of 3 (the first piece of a run of n is ((n-1)%3)+1 digits)
        if (number0) {
            size_t p = i;
            size_t ndigits = 0;
            size_t first_end = 0;
            // measure the run in digit characters, then take the first group's bytes
            size_t q = p;
            while (q < size) {
                const Cp c = at(s, size, q, table);
                if ((c.flags & kNumber) == 0) break;
                ++ndigits;
                q += c.len;
            }
            const size_t first = (ndigits - 1) % 3 + 1;
            size_t taken = 0;
            p = i;
            while (taken < first && p < size) {
                const Cp c = at(s, size, p, table);
                p += c.len;
                ++taken;
            }
            first_end = p;
            ends.push_back(first_end);
            i = first_end;
            continue;
        }

        // branch 5: punctuation and symbols, an optional single ASCII space before them, trailing [\r\n/]*
        {
            size_t k = i;
            if (s[i] == ' ') k = i + 1;
            size_t p = k;
            size_t punct_end = 0;
            while (p < size) {
                const Cp c = at(s, size, p, table);
                // [^\s\p{L}\p{N}]: marks are not letters, so they belong here - but a mark right after the start
                // was already taken by the word branches, which come first
                if ((c.flags & (kWhitespace | kLetter | kNumber)) != 0) break;
                p += c.len;
                punct_end = p;
            }
            if (punct_end > k) {
                while (p < size && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
                ends.push_back(p);
                i = p;
                continue;
            }
        }

        // branches 6-8: the whitespace
        if (space0) {
            size_t p = i;
            while (p < size) {
                const Cp c = at(s, size, p, table);
                if ((c.flags & kWhitespace) == 0) break;
                p += c.len;
            }
            // branch 6: the run ends with at least one \r or \n, trailing other whitespace left for later.
            // \r and \n are single bytes, so the trimming can scan bytes: anything else the tail holds is a
            // whitespace character the regex's backtracking would leave behind just the same.
            size_t t = p;
            while (t > i) {
                const uint8_t last = s[t - 1];
                if (last == '\r' || last == '\n') break;
                if (last == ' ' || last == '\t' || last == '\v' || last == '\f') {
                    --t;
                    continue;
                }
                break;   // a multi-byte whitespace: the trimming stops at it either way
            }
            if (t > i && (s[t - 1] == '\r' || s[t - 1] == '\n')) {
                ends.push_back(t);
                i = t;
                continue;
            }
            // branch 7: whitespace before whitespace or the end - the whole run when it reaches the end of the
            // text, else the run shortened by one character (the regex backtracks one off the maximal run)
            if (p == size) {
                ends.push_back(p);
                i = p;
                continue;
            }
            // count the run's characters: with two or more, branch 7 takes all but the last
            size_t nchars = 0, last_start = i;
            for (size_t q = i; q < p;) {
                const Cp c = at(s, size, q, table);
                last_start = q;
                q += c.len;
                ++nchars;
            }
            if (nchars >= 2) {
                ends.push_back(last_start);
                i = last_start;
                continue;
            }
            // branch 8: the single whitespace character
            ends.push_back(p);
            i = p;
            continue;
        }

        // every character is covered by a branch; a stray byte the decode refused still moves on
        ends.push_back(i + c0.len);
        i += c0.len;
    }
}

}  // namespace basalt::models::nemochonk
