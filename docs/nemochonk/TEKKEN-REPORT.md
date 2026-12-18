# Tekken tokenizer extraction report

Generated 2026-12-18 for the NemoChonk engine project.

## Result

`D:\nemochonk-work\tools\tekken_extract.py` extracts the NemoChonk `tekken.json` tokenizer into Basalt/Hugging-Face-style byte-level BPE tables and validates the extraction against the oracle in `mistral-common 1.13.1`.

**Validation result: 5053 / 5053 corpus cases exactly match the oracle: 100.000%.** The corpus produced 104,583 oracle token ids. There were no id mismatches, no decode mismatches, and no gaps in pretokenizer coverage.

Artifacts written:

| file | size (bytes) | SHA-256 |
|---|---:|---|
| `D:\nemochonk-work\weights-extract\vocab.json` | 5,989,252 | `cb401b7e22a897d8e449bc2b206fc0602baf8a52ba3c76209fc82c2c07e76946` |
| `D:\nemochonk-work\weights-extract\merges.txt` | 3,985,244 | `5d50379b1614a1e648dbe3abb1bd76bb425c2fbc283f9d1c07f8cc069e90841b` |
| `D:\nemochonk-work\weights-extract\token_type.json` | 524,289 | `29961f2f6a719d6eac5e915ba03f19c3a3ef7dcf11d5994ef3aa3d31aec20014` |
| `D:\nemochonk-work\weights-extract\specials.json` | 132,375 | `a931ca596369706eb3b52e42ba36f6c369c9b75a631207551746e99434145273` |
| `D:\nemochonk-work\weights-extract\validation.json` | 5,833 | `10130678e52faa85e629bc943d56d02d32e3bbd8d13669c324ecfb25e42de166` |

`token_type.json` is included because Basalt consumes it with `vocab.json` and `merges.txt`. `validation.json` is the machine-readable output of the validation run.

## Source and oracle

Input: `D:\nemochonk-work\weights\tekken.json`

Observed environment:

- Python 3.13.15
- `mistral_common 1.13.1`
- `tiktoken 0.14.0`
- `regex 2026.7.19`

The correct oracle import in mistral-common 1.13.1 is:

```python
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

oracle = Tekkenizer.from_file(r"D:\nemochonk-work\weights\tekken.json")
ids = oracle.encode(text, bos=False, eos=False)
```

The package does **not** expose `mistral_common.tokenizers`; the public module path has `tokens.tokenizers` in this version.

### ID layout

The input has:

- 261,144 regular mergeable tokens, regular ranks `0..261143`
- 1,000 special tokens, special ranks `0..999`
- total model vocabulary `262,144`
- regular ranks `0..255` exactly the 256 single-byte tokens in byte order
- tekken config version `v15`

`Tekkenizer` places specials at the beginning of the model vocabulary and shifts regular tokens by the number of specials:

```text
special rank s                  -> model id s
regular rank r                  -> model id r + 1000
```

Example: tiktoken's internal ranks for `hello world` are `[34909, 6451]`; `Tekkenizer.encode` returns `[35909, 7451]`.

The artifacts use these final model ids. No additional `+1000` offset should be applied inside Basalt.

## Exact pretokenizer regex

The `config.pattern` string is:

```text
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Alternatives in order:

1. `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
   - Optional one-codepoint prefix that is not CR, LF, a letter, or a number.
   - Then uppercase/titlecase/modifier/other letters and marks (`Lu Lt Lm Lo M`) zero or more times.
   - Then lowercase/modifier/other letters and marks (`Ll Lm Lo M`) one or more times.
2. `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`
   - Same optional prefix, but an uppercase-leaning word shape.
3. `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
   - Right-aligned three-digit grouping.
   - A run of 10 digits splits as `1 | 234 | 567 | 890`; a run of 5 as `12 | 345`.
   - This applies to all Unicode `\p{N}` codepoints, not just ASCII digits.
4. `\p{N}{1,2}`
   - In normal consecutive scanning this is unreachable because the preceding alternative always has a 1-, 2-, or 3-digit choice satisfying the lookahead. Keep it in documentation/tests anyway; it is part of the oracle pattern.
5. ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
   - Optional literal ASCII space (only `0x20`, not arbitrary whitespace), a run of characters that are not whitespace/letters/numbers, then trailing CR/LF/slash characters.
   - Example: `//\n` is one piece. `/` is explicitly in the trailing class so punctuation pieces can end in mixed newline/slash sequences.
6. `\s*[\r\n]+`
   - A whitespace sequence ending in one or more CR/LF characters.
7. `\s+(?!\S)`
   - Whitespace not followed by non-whitespace. As in GPT-style pretokenizers, this can leave the final whitespace codepoint for the next piece, allowing that whitespace to become the optional prefix of a following word.
8. `\s+`
   - Remaining whitespace.

Matching is leftmost-first in the alternative order above. It is not a longest-match rule.

Useful examples produced by the oracle regex:

| input | pretoken pieces |
|---|---|
| `1234567890` | `1`, `234`, `567`, `890` |
| `abcDEF` | `abc`, `DEF` |
| `ABCdef` | `ABCdef` |
| `hello_world` | `hello`, `_world` |
| `a/b//\n` | `a`, `/b`, `//\n` |
| two spaces then `x` (`"  x"`) | `" "`, `" x"` |
| `"   "` | `"   "` |

The Python validation uses the third-party `regex` package, which implements the `\p{Lu}` / `\p{Lt}` / `\p{M}` Unicode classes used by the pattern.

## Merge derivation

### Why naive split selection is insufficient

For every token of rank `r >= 256`, many byte strings have more than one split into lower-ranked vocabulary entries:

| metric | count |
|---|---:|
| multi-byte regular tokens | 260,888 |
| tokens with exactly one lower-rank split | 123,843 |
| tokens with multiple lower-rank splits | 137,045 |
| tokens with no valid split | 0 |
| tokens with valid splits but no lower-rank split | 0 |
| maximum number of lower-rank splits for one token | 65 |
| all valid split positions, diagnostic only | 532,391 |

The ambiguity is real even for spaces. Rank 284 is three spaces. It can be split as either:

- byte `space` (rank 32) + bytes `two spaces` (rank 256), or
- bytes `two spaces` (rank 256) + byte `space` (rank 32).

Only the second is correct for the greedy order. When three spaces are encoded, rank 256 first merges the leftmost pair of spaces, leaving `double-space + space`; rank 284 then combines those two pieces. The derived rule is therefore `rank256 + rank32 -> rank284`.

### Canonical inductive algorithm

The extractor uses this deterministic algorithm:

1. Initialize ranks `0..255` as the single-byte tokens.
2. Process regular ranks upward from 256.
3. For token rank `r`, merge the token's own byte sequence using only already-derived merge rules, all of which have priority below `r`.
4. Use exact BPE greedy semantics: lowest merge priority first, leftmost pair on a tie.
5. The reduction must stop at exactly two symbols. Those two symbols are the parents of rank `r`.
6. Append that parent pair as the merge rule for `r`, then continue with rank `r+1`.

Every one of the 260,888 multi-byte tokens reduced to exactly two lower-ranked parents. There were no derivation failures, no duplicate parent pairs, no tokens without valid splits, and no token requiring a parent of rank `>= r`.

The derivation uses the simple rescanning BPE implementation for the correctness-critical fixed-point pass. The faster linked-list/heap encoder used in validation is independently cross-checked against the simple implementation on deterministic whole-token, mutated-token, concatenated-token, and random byte sequences.

## Reference encoder semantics

The validation reference in `tekken_extract.py` implements:

1. Split text with the exact regex above.
2. Encode each pretoken piece as UTF-8 bytes.
3. If the complete piece is a vocabulary entry, return that entry directly.
4. Otherwise start with single-byte token ids and merge by lowest extracted merge priority, leftmost on a tie.
5. Add 1000 to every regular rank for comparison with model-vocabulary ids.

Step 3 matches tiktoken's production Rust implementation and Basalt's `ignore_merges` behavior. For this particular lower-rank-closed vocabulary the canonical merge tree also collapses an exact vocabulary entry to itself, but the fast path is part of the oracle semantics and should be retained.

No special literals are parsed during the raw oracle comparison. In `Tekkenizer`, special tokens are handled outside the inner tiktoken `Encoding`; its `special_tokens` map is empty. Thus raw input text such as `[INST]` or `<s>` is byte-BPE-tokenized as ordinary text unless a higher chat/instruct layer inserts special ids programmatically.

## Validation results

Command used for the final artifacts:

```bash
python D:\nemochonk-work\tools\tekken_extract.py --progress
```

The harness compares complete id sequences from:

```python
Tekkenizer.encode(text, bos=False, eos=False)
```

against the independent regex+merge encoder. It covers 53 curated cases plus 5,000 deterministic generated cases.

### Corpus exact-match summary

| metric | value |
|---|---:|
| total cases | 5,053 |
| exact cases | 5,053 |
| mismatched cases | 0 |
| exact match rate | 100.000% |
| oracle token ids compared | 104,583 |
| decode mismatches | 0 |
| cases with pretokenizer coverage gaps | 0 |

### Category results

| category | cases | exact | oracle tokens |
|---|---:|---:|---:|
| English prose | 3 | 3 | 99 |
| Python code | 2 | 2 | 126 |
| C++ code | 2 | 2 | 98 |
| multilingual text | 7 | 7 | 136 |
| Unicode/marks | 2 | 2 | 65 |
| curated mixed case | 1 | 1 | 22 |
| targeted case shapes | 3 | 3 | 46 |
| numbers | 3 | 3 | 135 |
| targeted number lengths | 16 | 16 | 272 |
| whitespace edge cases | 6 | 6 | 72 |
| empty string | 1 | 1 | 0 |
| emoji | 2 | 2 | 119 |
| special-token-looking text | 2 | 2 | 52 |
| URLs/punctuation/case shapes | 1 | 1 | 30 |
| long repetition | 2 | 2 | 869 |
| generated mixed | 3,332 | 3,332 | 80,301 |
| generated numbers | 417 | 417 | 7,024 |
| generated whitespace | 417 | 417 | 5,405 |
| generated case shapes | 417 | 417 | 5,723 |
| generated vocabulary mixes | 417 | 417 | 3,989 |

The generated vocabulary-mix cases deliberately concatenate real vocabulary strings. These are adversarial cases for merge derivation because they create adjacent-token boundaries rarely seen in ordinary prose.

### Exhaustive token inventory

Every multi-byte regular token was also checked as standalone text where possible:

| metric | count |
|---|---:|
| multi-byte regular tokens | 260,888 |
| valid UTF-8 token byte strings | 258,548 |
| invalid UTF-8 token byte strings | 2,340 |
| valid UTF-8 tokens with exact oracle/reference id sequence | 258,548 |
| valid UTF-8 tokens encoding to their own single id | 258,546 |
| valid UTF-8 exact sequences split by the pretokenizer | 2 |
| valid UTF-8 id mismatches | 0 |
| valid UTF-8 decode round-trips | 258,548 |

The only two valid UTF-8 entries that do not encode as their own single id are:

| regular rank | model id | bytes | result ids | reason |
|---:|---:|---|---|---|
| 12,999 | 13,999 | `0a 2f 2f` (`"\n//"`) | `[1010, 1518]` | regex pieces are `"\n"` and `"//"` |
| 32,621 | 33,621 | `0a 2f` (`"\n/"`) | `[1010, 1047]` | regex pieces are `"\n"` and `"/"` |

These are not extraction errors: the oracle produces the same split ids. The entries are unreachable as single tokens from standalone text because the whitespace alternative consumes the leading newline before the punctuation alternative can include it.

The 2,340 invalid UTF-8 entries are byte fragments, often truncated or partial UTF-8 sequences such as rank 267 (`e0 a4`). They cannot be standalone Unicode input strings, so a single-token text round-trip is not defined for them. They are still required in a byte-level tokenizer because valid UTF-8 input can be split into such byte sequences internally. Decode correctness is determined on the concatenated byte stream, not by decoding each token independently.

## Artifact formats

All files use UTF-8. `merges.txt` uses LF line endings, no CRLF, and no `#version` header because Basalt's parser expects every line to be a merge pair.

### `vocab.json`

A compact JSON object:

```text
{
  "token-key": model-id,
  ...
}
```

- Exactly 262,144 entries.
- Model ids are exactly `0..262143`, each once.
- Special ids `0..999` use their literal token strings as keys.
- Regular rank `r` is stored at id `r+1000` and keyed by its GPT-2 byte-alphabet spelling.

Byte alphabet: bytes `0x21..0x7e`, `0xa1..0xac`, and `0xae..0xff` map to the same Unicode codepoint. The other 68 byte values map to `U+0100..U+0143` in byte order. This makes every byte sequence representable as printable JSON text. No collisions were found between special literals and regular byte-alphabet keys.

### `merges.txt`

- Exactly 260,888 LF-terminated lines.
- Line format: `spelled-left-token + " " + spelled-right-token`.
- Line 0 is the canonical parent merge for regular rank 256; line `k` is for regular rank `256+k`.
- Merge priority is the line order, lowest first. Because result ranks are consecutive and emitted in ascending rank order, this ordering exactly matches the extraction's rank priorities.
- There is one canonical split per multi-byte token, not all 532,391 superficially valid split positions.

### `token_type.json`

A compact JSON array of length 262,144:

- `1` for the 261,144 normal regular tokens at ids `1000..262143`
- `3` for control specials
- `4` for non-control/user-defined specials

Counts: 261,144 entries of type 1; 998 entries of type 3; 2 entries of type 4.

### `specials.json`

`specials.json` is a NemoChonk-specific metadata file (`format: nemochonk-tekken-specials-v1`) containing:

- source path and tekken version
- total/regular/special vocabulary sizes
- the regular-id offset (1000)
- the exact pretokenizer regex
- an `important` map for frequently used tokens
- all 1,000 specials with `id`, `rank`, `token`, `is_control`, and `token_type`

### `validation.json`

Machine-readable validation output: exact-match counts, per-category counts, mismatch examples (empty for the final run), regex coverage failures (zero), and the exhaustive token-inventory results.

## Special-token inventory

There are 28 named specials and 972 filler specials of the form `<SPECIAL_n>`. The named entries are:

| id | token | kind | token_type |
|---:|---|---|---:|
| 0 | `<unk>` | control | 3 |
| 1 | `<s>` | control | 3 |
| 2 | `</s>` | control | 3 |
| 3 | `[INST]` | control | 3 |
| 4 | `[/INST]` | control | 3 |
| 5 | `[AVAILABLE_TOOLS]` | control | 3 |
| 6 | `[/AVAILABLE_TOOLS]` | control | 3 |
| 7 | `[TOOL_RESULTS]` | control | 3 |
| 8 | `[/TOOL_RESULTS]` | control | 3 |
| 9 | `[TOOL_CALLS]` | control | 3 |
| 10 | `[IMG]` | control | 3 |
| 11 | `<pad>` | control | 3 |
| 12 | `[IMG_BREAK]` | control | 3 |
| 13 | `[IMG_END]` | control | 3 |
| 14 | `[PREFIX]` | control | 3 |
| 15 | `[MIDDLE]` | control | 3 |
| 16 | `[SUFFIX]` | control | 3 |
| 17 | `[SYSTEM_PROMPT]` | control | 3 |
| 18 | `[/SYSTEM_PROMPT]` | control | 3 |
| 19 | `[TOOL_CONTENT]` | control | 3 |
| 24 | `[AUDIO]` | control | 3 |
| 25 | `[BEGIN_AUDIO]` | control | 3 |
| 32 | `[ARGS]` | control | 3 |
| 33 | `[CALL_ID]` | control | 3 |
| 34 | `[THINK]` | user-defined | 4 |
| 35 | `[/THINK]` | user-defined | 4 |
| 36 | `[MODEL_SETTINGS]` | control | 3 |
| 37 | `[/MODEL_SETTINGS]` | control | 3 |

Important ids:

- BOS: `<s>` = 1
- EOS: `</s>` = 2
- UNK: `<unk>` = 0
- PAD: `<pad>` = 11
- tool calls: `[TOOL_CALLS]` = 9, `[ARGS]` = 32, `[CALL_ID]` = 33, `[TOOL_CONTENT]` = 19, `[TOOL_RESULTS]` = 7

The two `[THINK]` tokens are the only non-control specials. Basalt's token-type semantics intentionally match type-4 literals even when `parse_special` is false, while raw `Tekkenizer.encode` treats those literal strings as ordinary text. This is not a table error; it is a semantic difference the serving layer must handle deliberately. Control type-3 literals only match when `parse_special` is set.

## Recommendations for Basalt `pretok_tekken`

1. **Start from `src/models/inkling2/pretok_inkling2.cpp`.** Its implementation already has the UTF-8 byte-offset structure, Unicode case tables, mark handling, punctuation branch, and whitespace logic needed for the first two and last four Tekken alternatives.
2. **Remove the contraction suffix logic.** Tekken has no `(?i:'s|'t|'re|'ve|'m|'ll|'d)?` suffix. The contraction hook should be identity/absent.
3. **Replace the numeric branch.** Inkling's plain `\p{N}{1,3}` is not Tekken's right-aligned grouping. At the start of a maximal Unicode-`\p{N}` run of length `L`, end the first piece after `((L - 1) % 3) + 1` numeric codepoints; subsequent pieces are exactly three numeric codepoints. Equivalently: `1234567 -> 1 | 234 | 567`. Implement by scanning codepoints, not bytes.
4. **Use Unicode categories exactly.** `Lu`, `Lt`, `Ll`, `Lm`, `Lo`, `M`, `L`, `N`, and `\s` are Unicode classes, not ASCII tests. Do not approximate case with ASCII. Keep the same Unicode Character Database version as the oracle validation; rare/newly assigned codepoints are exactly where table skew would appear.
5. **Preserve alternative order.** The first matching alternative wins. In particular, word alternatives run before numeric, punctuation, and whitespace alternatives.
6. **Preserve the optional prefix rules exactly.** The word prefix is any one codepoint except CR/LF/letter/number. The punctuation prefix is only the literal ASCII space. Do not generalize it to all whitespace.
7. **Preserve trailing punctuation behavior.** After the non-whitespace/non-letter/non-number run, consume the entire trailing `[\r\n/]*` sequence.
8. **Preserve GPT-style whitespace chunking.** `\s+(?!\S)` deliberately leaves whitespace available to become a following word's optional prefix. `"  x"` must split as `" "` and `" x"`, not as `"  "` and `"x"`.
9. **Enable `ignore_merges`.** Register the tekken pretokenizer with the ignore-merges/whole-piece fast path. This is the oracle's observable tiktoken behavior and is already supported by `Tokenizer::set_ignore_merges`.
10. **Treat pretoken pieces as bytes.** Do not run byte-to-unicode decoding or UTF-8 validity checks on a piece before BPE. Tokens may be partial UTF-8 byte sequences even though complete input text is valid UTF-8.
11. **Restart pretokenization at segment/cut boundaries.** Chat templates concatenate segments. A whitespace or punctuation prefix must not incorrectly cross a segment boundary. Basalt's existing `cuts` mechanism is the right place to enforce this.
12. **Use final ids directly.** The extracted `vocab.json` already places regular tokens at `rank+1000`; do not add another special-token offset in C++.
13. **Handle type-4 think tags deliberately.** Decide whether raw user input should follow Basalt's normal type-4 literal behavior or raw tekken behavior, and document/test that choice. Structured prompt construction should insert specials as ids rather than relying on accidental literal parsing.

Golden raw-encoding checks for the C++ implementation (no BOS/EOS added):

| input | expected ids |
|---|---|
| empty string | `[]` |
| `hello world` | `[35909, 7451]` |
| `Hello world` | `[21424, 7451]` |
| three spaces | `[1284]` |
| `1234567890` | `[1049, 16557, 28299, 22756]` |
| `x\n//y\n/z` | `[1120, 1010, 1518, 1121, 1010, 61709]` |

With `bos=True, eos=True`, `hello world` is `[1, 35909, 7451, 2]`.

## Caveats

- The 100% result is an exact empirical validation over the reproducible corpus plus an exhaustive standalone-token inventory, not a mathematical proof over the infinite set of possible strings.
- The extraction is specific to this vocabulary's validated lower-rank closure. Arbitrary tiktoken vocabularies can have inverted or otherwise noncanonical rank structure; Basalt's existing Qwen4/tiktoken conversion notes show why a one-split assumption must not be generalized blindly. For this tekken file, the inductive derivation succeeded for every token and matched the oracle exactly in validation.
- Any C++ Unicode table version drift can change pretokenization on rare codepoints without affecting ordinary ASCII tests. Re-run oracle parity with multilingual and non-BMP cases after implementing `pretok_tekken`.
