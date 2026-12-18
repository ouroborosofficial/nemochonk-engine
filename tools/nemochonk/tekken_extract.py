"""Extract and validate the NemoChonk tekken byte-level BPE tokenizer.

The input is Mistral's tekken.json format: regular tokens have byte-string ranks,
while the first 1000 model-vocabulary ids are special tokens.  The output layout is
Basalt's vocab.json + merges.txt + token_type.json layout, plus a specials.json
that preserves the special-token metadata and the exact pretokenizer pattern.

The validation path is deliberately independent of tiktoken's implementation: it
uses the regex package for pre-tokenization, the merge table derived here, and a
small exact greedy BPE encoder.  It compares whole token-id sequences with
mistral_common.tokens.tokenizers.tekken.Tekkenizer, the oracle shipped in
mistral-common 1.13.1.
"""

from __future__ import annotations

import argparse
import base64
import heapq
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import regex
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

DEFAULT_INPUT = Path(r"D:\nemochonk-work\weights\tekken.json")
DEFAULT_OUT_DIR = Path(r"D:\nemochonk-work\weights-extract")
DEFAULT_FUZZ_CASES = 5000


# ---------------------------------------------------------------------------
# Input model


@dataclass(frozen=True)
class SpecialToken:
    rank: int
    text: str
    is_control: bool

    @property
    def token_type(self) -> int:
        # Basalt/Hugging Face token types: 3 = control, 4 = user-defined.
        return 3 if self.is_control else 4


@dataclass(frozen=True)
class TekkenModel:
    path: Path
    pattern: str
    version: str
    tokens: tuple[bytes, ...]          # regular rank -> bytes; ranks are 0..regular_count-1
    specials: tuple[SpecialToken, ...] # special rank == model id, 0..999 for this checkpoint
    regular_count: int
    num_special_tokens: int
    vocab_size: int

    @property
    def regular_id_offset(self) -> int:
        return self.num_special_tokens


def load_tekken(path: Path) -> TekkenModel:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    config = raw.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{path}: missing config object")
    pattern = config.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"{path}: config.pattern is missing or not a string")

    vocab_entries = raw.get("vocab")
    if not isinstance(vocab_entries, list):
        raise ValueError(f"{path}: missing vocab list")
    by_rank: dict[int, bytes] = {}
    seen_bytes: set[bytes] = set()
    for index, entry in enumerate(vocab_entries):
        try:
            rank = int(entry["rank"])
            token_bytes = base64.b64decode(entry["token_bytes"], validate=True)
        except Exception as exc:
            raise ValueError(f"{path}: bad vocab entry at list index {index}") from exc
        if rank in by_rank:
            raise ValueError(f"{path}: duplicate regular rank {rank}")
        if token_bytes in seen_bytes:
            raise ValueError(f"{path}: duplicate regular token bytes at rank {rank}")
        by_rank[rank] = token_bytes
        seen_bytes.add(token_bytes)

    regular_count = len(by_rank)
    if sorted(by_rank) != list(range(regular_count)):
        raise ValueError(f"{path}: regular ranks are not contiguous 0..{regular_count - 1}")
    tokens = tuple(by_rank[i] for i in range(regular_count))
    if regular_count < 256 or any(tokens[i] != bytes((i,)) for i in range(256)):
        raise ValueError(f"{path}: ranks 0..255 are not the byte alphabet in byte order")

    special_entries = raw.get("special_tokens")
    if not isinstance(special_entries, list):
        raise ValueError(f"{path}: missing special_tokens list")
    specials_by_rank: dict[int, SpecialToken] = {}
    for index, entry in enumerate(special_entries):
        try:
            special = SpecialToken(
                rank=int(entry["rank"]),
                text=str(entry["token_str"]),
                is_control=bool(entry["is_control"]),
            )
        except Exception as exc:
            raise ValueError(f"{path}: bad special token at list index {index}") from exc
        if special.rank in specials_by_rank:
            raise ValueError(f"{path}: duplicate special rank {special.rank}")
        specials_by_rank[special.rank] = special
    num_special_tokens = len(specials_by_rank)
    if sorted(specials_by_rank) != list(range(num_special_tokens)):
        raise ValueError(f"{path}: special ranks are not contiguous 0..{num_special_tokens - 1}")
    specials = tuple(specials_by_rank[i] for i in range(num_special_tokens))
    if len({s.text for s in specials}) != len(specials):
        raise ValueError(f"{path}: duplicate special-token strings")

    declared_specials = int(config.get("default_num_special_tokens", num_special_tokens))
    declared_vocab_size = int(config.get("default_vocab_size", regular_count + declared_specials))
    if declared_specials != num_special_tokens:
        raise ValueError(
            f"{path}: config default_num_special_tokens={declared_specials}, "
            f"but special_tokens contains {num_special_tokens}"
        )
    vocab_size = declared_vocab_size
    if vocab_size != regular_count + num_special_tokens:
        raise ValueError(
            f"{path}: config default_vocab_size={vocab_size}, but regular+special="
            f"{regular_count + num_special_tokens}"
        )

    return TekkenModel(
        path=path,
        pattern=pattern,
        version=str(config.get("version", "")),
        tokens=tokens,
        specials=specials,
        regular_count=regular_count,
        num_special_tokens=num_special_tokens,
        vocab_size=vocab_size,
    )


# ---------------------------------------------------------------------------
# Exact greedy BPE merge machinery.  Rules are keyed by regular-token id pair
# and contain (merge priority, resulting regular-token id).


def _push_rule(
    heap: list[tuple[int, int, int, int, int, int]],
    rules: dict[tuple[int, int], tuple[int, int]],
    ids: list[int],
    next_index: list[int],
    alive: list[bool],
    versions: list[int],
    pos: int,
) -> None:
    if pos < 0 or not alive[pos]:
        return
    right = next_index[pos]
    if right < 0:
        return
    hit = rules.get((ids[pos], ids[right]))
    if hit is None:
        return
    rank, result = hit
    heapq.heappush(heap, (rank, pos, versions[pos], ids[pos], ids[right], result))


def merge_symbols(ids_in: Iterable[int], rules: dict[tuple[int, int], tuple[int, int]]) -> list[int]:
    """Merge `ids_in` by lowest rule priority, leftmost on a tie.

    This is the Hugging Face/Basalt pair-merge semantics.  The implementation is
    a linked list plus a lazy heap; stale heap entries are rejected by position
    generation, adjacency, and current symbol ids.  Positions are the initial
    byte indexes, which preserve left-to-right order after merges because every
    merged span keeps the index of its left edge.
    """
    ids = list(ids_in)
    n = len(ids)
    if n <= 1:
        return ids

    prev_index = [i - 1 for i in range(n)]
    next_index = [i + 1 for i in range(n - 1)] + [-1]
    alive = [True] * n
    versions = [0] * n
    heap: list[tuple[int, int, int, int, int, int]] = []
    for pos in range(n - 1):
        _push_rule(heap, rules, ids, next_index, alive, versions, pos)

    while heap:
        rank, pos, version, left_id, right_id, result = heapq.heappop(heap)
        if not alive[pos] or versions[pos] != version:
            continue
        right = next_index[pos]
        if right < 0 or not alive[right]:
            continue
        if ids[pos] != left_id or ids[right] != right_id:
            continue
        if rules.get((left_id, right_id)) != (rank, result):
            continue

        ids[pos] = result
        alive[right] = False
        versions[pos] += 1
        versions[right] += 1
        after_right = next_index[right]
        next_index[pos] = after_right
        if after_right >= 0:
            prev_index[after_right] = pos
        next_index[right] = -1
        prev_index[right] = -1

        _push_rule(heap, rules, ids, next_index, alive, versions, prev_index[pos])
        _push_rule(heap, rules, ids, next_index, alive, versions, pos)

    # Every live node is represented by the initial index of its left edge, so
    # scanning initial indexes returns the final symbols in left-to-right order.
    return [ids[i] for i in range(n) if alive[i]]


def merge_symbols_simple(ids_in: Iterable[int], rules: dict[tuple[int, int], tuple[int, int]]) -> list[int]:
    """Small, obviously correct merge implementation used as a self-check."""
    ids = list(ids_in)
    while len(ids) > 1:
        best_pos = -1
        best_rank = 1 << 60
        best_result = -1
        for i in range(len(ids) - 1):
            hit = rules.get((ids[i], ids[i + 1]))
            if hit is not None and hit[0] < best_rank:
                best_pos = i
                best_rank, best_result = hit
        if best_pos < 0:
            break
        ids[best_pos : best_pos + 2] = [best_result]
    return ids


@dataclass(frozen=True)
class MergeRule:
    rank: int          # regular-token rank/result id, and therefore canonical priority order
    left: int
    right: int
    split: int         # byte length of the left part within the result token


@dataclass(frozen=True)
class MergeDerivation:
    rules_by_pair: dict[tuple[int, int], tuple[int, int]]
    merge_rules: tuple[MergeRule, ...]
    multi_lower_split_tokens: int
    single_lower_split_tokens: int
    no_valid_split_tokens: int
    valid_no_lower_split_tokens: int
    all_valid_split_count: int
    max_lower_splits: int


def derive_merges(model: TekkenModel) -> MergeDerivation:
    """Derive one canonical parent split for every multi-byte regular token.

    Ranks are processed upward.  For token rank r, all lower-ranked merge rules
    are already fixed.  Greedy merging of the token's own bytes with exactly
    those rules must stop at precisely two symbols; those two symbols are the
    final merge that creates rank r.  This resolves the frequent ambiguity of a
    byte string having several lower-ranked vocabulary splits (for example
    three spaces can be split as space+double-space or double-space+space).
    """
    tokens = model.tokens
    rules_by_pair: dict[tuple[int, int], tuple[int, int]] = {}
    merge_rules: list[MergeRule] = []

    multi_lower = 0
    single_lower = 0
    no_valid = 0
    valid_no_lower = 0
    all_valid_split_count = 0
    max_lower_splits = 0
    rank_of = {piece: rank for rank, piece in enumerate(tokens)}

    for rank in range(256, model.regular_count):
        token = tokens[rank]
        valid_splits: list[tuple[int, int, int]] = []
        lower_splits: list[tuple[int, int, int]] = []
        for split in range(1, len(token)):
            left_rank = rank_of.get(token[:split])
            right_rank = rank_of.get(token[split:])
            if left_rank is None or right_rank is None:
                continue
            valid_splits.append((split, left_rank, right_rank))
            if left_rank < rank and right_rank < rank:
                lower_splits.append((split, left_rank, right_rank))
        all_valid_split_count += len(valid_splits)
        max_lower_splits = max(max_lower_splits, len(lower_splits))
        if not valid_splits:
            no_valid += 1
        elif not lower_splits:
            valid_no_lower += 1
        elif len(lower_splits) == 1:
            single_lower += 1
        else:
            multi_lower += 1

        # Byte value equals regular-token rank for ranks 0..255; this was
        # validated when the model was loaded.  Derivation uses the small
        # rescan implementation rather than the performance heap: it is the
        # correctness-critical fixed-point computation and still takes only
        # about a second for this vocabulary.
        reduced = merge_symbols_simple(token, rules_by_pair)
        if len(reduced) != 2:
            raise ValueError(
                f"merge derivation failed at rank {rank}: lower rules reduce "
                f"{token.hex()} to {len(reduced)} symbols, not 2"
            )
        left, right = reduced
        if tokens[left] + tokens[right] != token:
            raise ValueError(f"merge derivation failed at rank {rank}: derived parts do not concatenate")
        if not (left < rank and right < rank):
            raise ValueError(f"merge derivation failed at rank {rank}: parent ranks are not lower")
        if (left, right) in rules_by_pair:
            raise ValueError(f"merge derivation failed at rank {rank}: duplicate parent pair")

        rules_by_pair[(left, right)] = (rank, rank)
        split = len(tokens[left])
        merge_rules.append(MergeRule(rank=rank, left=left, right=right, split=split))


    expected = model.regular_count - 256
    if len(merge_rules) != expected:
        raise AssertionError(f"derived {len(merge_rules)} merges, expected {expected}")
    if no_valid or valid_no_lower:
        raise ValueError(
            f"vocabulary is not lower-rank closed: no_valid={no_valid}, valid_no_lower={valid_no_lower}"
        )

    return MergeDerivation(
        rules_by_pair=rules_by_pair,
        merge_rules=tuple(merge_rules),
        multi_lower_split_tokens=multi_lower,
        single_lower_split_tokens=single_lower,
        no_valid_split_tokens=no_valid,
        valid_no_lower_split_tokens=valid_no_lower,
        all_valid_split_count=all_valid_split_count,
        max_lower_splits=max_lower_splits,
    )


def validate_merge_implementations(
    derivation: MergeDerivation, model: TekkenModel, cases: int = 2000
) -> None:
    """Cross-check the heap merge loop with the simple scan on deterministic inputs.

    The inputs are not only whole vocabulary entries: random byte strings,
    mutated entries, and concatenated entries exercise stale heap entries,
    leftmost ties, partial merge trees, and sequences that cannot collapse to
    one token.  XorShift64 is defined later in the module but exists by the
    time this function is called.
    """
    rng = XorShift64(0xB17E57A11)
    checked = 0

    def check(sequence: Iterable[int], label: str) -> None:
        nonlocal checked
        data = list(sequence)
        fast = merge_symbols(data, derivation.rules_by_pair)
        slow = merge_symbols_simple(data, derivation.rules_by_pair)
        if fast != slow:
            raise AssertionError(f"heap/simple merge mismatch on {label}: {fast} != {slow}")
        checked += 1

    stride = max(1, (model.regular_count - 256) // max(1, cases // 2))
    for rank in range(256, model.regular_count, stride):
        check(model.tokens[rank], f"token rank {rank}")

    alphabet = list(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789     \n\t.,!?_-+*/()[]{}<>")
    for case in range(cases):
        mode = case % 3
        if mode == 0:
            length = 1 + rng.below(100)
            data = [alphabet[rng.below(len(alphabet))] for _ in range(length)]
        elif mode == 1:
            rank = 256 + rng.below(model.regular_count - 256)
            data = list(model.tokens[rank])[:160]
            if data:
                pos = rng.below(len(data) + 1)
                data[pos:pos] = [alphabet[rng.below(len(alphabet))]]
        else:
            left_rank = 256 + rng.below(model.regular_count - 256)
            right_rank = 256 + rng.below(model.regular_count - 256)
            data = list((model.tokens[left_rank] + model.tokens[right_rank])[:160])
        check(data, f"generated case {case}")

    if checked < cases:
        raise AssertionError(f"merge implementation self-check covered only {checked} cases")


# ---------------------------------------------------------------------------
# Reference encoder: regex pre-tokenization + extracted merge table.


class ReferenceEncoder:
    def __init__(self, model: TekkenModel, derivation: MergeDerivation):
        self.model = model
        self.derivation = derivation
        self.pattern = regex.compile(model.pattern)
        self.rank_of = {piece: rank for rank, piece in enumerate(model.tokens)}

    def encode_regular_ranks(self, text: str) -> list[int]:
        out: list[int] = []
        for match in self.pattern.finditer(text):
            piece = match.group(0).encode("utf-8")
            whole = self.rank_of.get(piece)
            if whole is not None:
                # tiktoken's Rust implementation first returns a piece that is
                # itself a vocabulary entry.  This is observable on adversarial
                # vocabularies and is the reason Basalt needs ignore_merges.
                out.append(whole)
                continue
            out.extend(merge_symbols(piece, self.derivation.rules_by_pair))
        return out

    def encode(self, text: str) -> list[int]:
        """Encode in model-vocabulary ids (regular ranks shifted by 1000)."""
        offset = self.model.regular_id_offset
        return [rank + offset for rank in self.encode_regular_ranks(text)]

    def pretokenize(self, text: str) -> list[str]:
        return [match.group(0) for match in self.pattern.finditer(text)]


# ---------------------------------------------------------------------------
# GPT-2 byte alphabet used by Basalt/Hugging Face byte-level BPE vocabularies.


def byte_alphabet() -> dict[int, str]:
    plain = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cps = plain[:]
    n = 0
    for byte in range(256):
        if byte not in plain:
            plain.append(byte)
            cps.append(256 + n)
            n += 1
    return dict(zip(plain, map(chr, cps)))


BYTE_TO_CHAR = byte_alphabet()


def spell(raw: bytes) -> str:
    return "".join(BYTE_TO_CHAR[b] for b in raw)


# ---------------------------------------------------------------------------
# Validation corpus.  Deterministic xorshift generator: no random module, so
# every run compares exactly the same strings.


class XorShift64:
    def __init__(self, seed: int):
        self.state = seed & ((1 << 64) - 1) or 0x9E3779B97F4A7C15

    def next(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 7
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        self.state = x & 0xFFFFFFFFFFFFFFFF
        return self.state

    def below(self, n: int) -> int:
        if n <= 0:
            raise ValueError("below() needs n > 0")
        return self.next() % n

    def choice(self, values):
        return values[self.below(len(values))]


def curated_corpus() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []

    def add(category: str, text: str) -> None:
        cases.append((category, text))

    add("empty", "")
    add("english", "The quick brown fox jumps over the lazy dog.\n")
    add(
        "english",
        "Tokenization is a compression problem in disguise: byte-pair encoding "
        "learns frequent substrings, but pre-tokenization decides which substrings "
        "are ever allowed to merge. Contractions like it's, we'll, and they'd matter.",
    )
    add(
        "english",
        "In a sufficiently long paragraph, repeated words and phrases exercise the "
        "same merge paths many times. The quick brown fox jumps over the lazy dog; "
        "the quick brown fox jumps over the lazy dog again and again.",
    )
    add(
        "code-python",
        "def fibonacci(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    a, b = 0, 1\n"
        "    for _ in range(n - 1):\n"
        "        a, b = b, a + b\n"
        "    return b\n"
        "\n"
        "print(f'fib(10)={fibonacci(10)}')\n",
    )
    add(
        "code-python",
        "import json, base64\n"
        "values = [x*x for x in range(128) if (x % 7) != 3]\n"
        "payload = {'ok': True, 'values': values, 'none': None}\n"
        "assert json.dumps(payload, sort_keys=True)\n",
    )
    add(
        "code-cpp",
        "#include <iostream>\n"
        "#include <vector>\n"
        "int main() {\n"
        "  std::vector<int> xs{1, 2, 3, 5, 8, 13};\n"
        "  for (auto x : xs) std::cout << x << '\\n';\n"
        "  return 0;\n"
        "}\n",
    )
    add(
        "code-cpp",
        "template<typename T> T add(T a, T b) { return a + b; }\n"
        "// comments, operators && || != <= >= -> :: ++ --, and string literals \"abc\"\n",
    )
    add("multilingual", "こんにちは世界。これは日本語の文章です。\n")
    add("multilingual", "你好，世界！这是一段中文文本，包含标点、数字1234567和换行。\n")
    add("multilingual", "한국어 텍스트도 테스트합니다. 안녕하세요, 세계!\n")
    add("multilingual", "مرحبا بالعالم. هذا نص عربي مع أرقام ١٢٣٤٥٦٧٨٩٠ وعلامات ترقيم.\n")
    add("multilingual", "हिन्दी भाषा में लिखा गया यह वाक्य संयुक्त अक्षरों और मात्राओं की जाँच करता है।\n")
    add("multilingual", "ภาษาไทยเป็นภาษาที่ไม่มีการเว้นวรรคระหว่างคำในประโยคทั่วไป\n")
    add("multilingual", "Привет, мир! Русский текст с буквами ё, Ё, тире — и кавычками «как здесь».\n")
    add("unicode", "ÀÉÎÕÜ æøå ß çñ İı Şş Ğğ Œœ Žž αβγδε Ωμέγα 𝐀𝐁𝐂𝐃𝐄𝐅\n")
    add("unicode", "combining marks: é â ö न्‍ क्ष त्र ज्ञ; variation selectors: ✈️ ❤️\n")
    add(
        "numbers",
        "0 1 9 10 12 99 100 123 999 1000 1234 12345 123456 1234567 12345678 "
        "123456789 1234567890 123456789012345678901234567890\n",
    )
    add("numbers", "3.141592653589793, 1,000,000.00, -42, +77, 1e-9, 6.02214076e23, 0xDEADBEEF\n")
    add("numbers", "111222333444555666777888999000 / 2026-12-18T23:59:59.123456789Z\n")
    add("whitespace", "  leading spaces, trailing spaces  \n")
    add("whitespace", "\n\n\nthree leading newlines and trailing newlines\n\n\n")
    add("whitespace", "tabs\tand\tdouble tabs\t\tcarriage\r\nreturns\r\nand form feed\ffin\n")
    add("whitespace", "unicode spaces: a b c d e\u3000f\n")
    add("whitespace", "trailing whitespace before EOF:    ")
    add("whitespace", "\t  \n \t\r\n   mixed \u00a0 whitespace \u2003\n")
    add("emoji", "😀😃😄😁😆😅😂🤣😊😇🙂🙃😉😍😘😜🤪🤔🤨😐😴🤯🥳😎🤖👻🔥🚀✨🎉\n")
    add("emoji", "family👨‍👩‍👧‍👦 zwj, skin tone 👍🏽👍🏿, flags 🇺🇸🇯🇵🇪🇺, keycap 1️⃣ #️⃣ *️⃣\n")
    add("special-literal-text", "[INST] ordinary text [/INST] <s> </s> [TOOL_CALLS] [THINK]x[/THINK]\n")
    add("special-literal-text", "<SPECIAL_20> <SPECIAL_999> literals are ordinary input text for Tekkenizer.encode().\n")
    add("urls-punctuation", "email@test.com https://example.com/path?q=1&r=2 #hashtag @user C++ C# .net a/b//c///\n")
    add("case", "lowercase UPPERCASE TitleCase camelCase PascalCase XMLHTTPRequest ABCdefGHIjklMNOP\n")
    add("long-repeat", "abcabcabcabcabcabcabcabcabcabc" * 20 + "\n")
    add("long-repeat", ("    indented block\n" * 80) + ("0123456789" * 80) + "\n")

    # Every digit length up to 100 exercises the right-aligned 3-digit numeric
    # grouping branch and its interaction with surrounding whitespace.
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 31, 64, 100):
        add("numbers-targeted", "x" + "1" * n + "y " + "7" * n + "\n")
    # Mixed-case shapes exercise both word alternatives of the regex.
    for text in (
        "a AB ABC ABCd ABCDef ABCDefg abcDEF ABCdefHIJ",
        "McDonald O'Brien D'Angelo l'amour rock'n'roll",
        "İIıi Titlecaseǅǆ GreekΑΒΓαβγ",
    ):
        add("case-targeted", text)
    return cases


def generated_corpus(model: TekkenModel, count: int) -> list[tuple[str, str]]:
    """Build the deterministic fuzz corpus.

    The fragments deliberately cover every regex alternative: cased words,
    digits and digit grouping, punctuation with/without a leading literal space,
    CR/LF-sensitive pieces, ordinary whitespace, Unicode letters/marks, emoji,
    special-token-looking literals, and real vocabulary strings.  A fixed
    xorshift stream makes the corpus byte-for-byte reproducible.
    """
    rng = XorShift64(0xC0FFEE157E)
    fragments: list[str] = []
    fragments += list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    fragments += [
        " ", "  ", "   ", "\n", "\n\n", "\r\n", "\t", "\u00a0", "\u2003", "\u3000",
        "/", "//", "\\", "_", "-", ".", ",", "!", "?", ":", ";", "'", '"', "(", ")", "[", "]",
        "{", "}", "<", ">", "=", "+", "*", "&", "|", "@", "#", "$", "%", "`", "~",
    ]
    fragments += [
        "the", "The", "THE", "hello", "Hello", "HELLO", "world", "World", "def", "return",
        "std", "cout", "int", "main", "tokenization", "Tokenization", "XMLHTTP", "ABCdef",
    ]
    fragments += [
        "0", "1", "12", "123", "1234", "12345", "123456", "1234567", "1234567890",
        "3.14159", "1,000,000", "2026-12-18", "0xDEADBEEF",
    ]
    fragments += [
        "é", "à", "ü", "ß", "æ", "ø", "å", "À", "É", "Î", "Õ", "Ü", "İ", "ı", "ç", "ñ",
        "中", "文", "日", "本", "語", "こんにちは", "世界", "한국어", "안녕", "مرحبا", "بالعالم",
        "हिन्दी", "भाषा", "क्ष", "त्र", "ไทย", "ภาษา", "Привет", "мир", "αβγ", "Ωμέγα",
        "😀", "🚀", "❤️", "🇺🇸", "👨‍👩‍👧‍👦", "👍🏽", "́", "्", "َ", "️",
    ]
    fragments += ["[INST]", "[/INST]", "<s>", "</s>", "[TOOL_CALLS]", "[THINK]", "[/THINK]"]

    # Add real vocabulary entries that are valid UTF-8.  The stride sample is
    # deterministic and covers the whole rank range; longest entries are added
    # separately because they exercise deep merge trees.
    vocab_strings: list[str] = []
    regular_span = model.regular_count - 256
    for i in range(8192):
        rank = 256 + ((i * 7919) % regular_span)
        try:
            text = model.tokens[rank].decode("utf-8")
        except UnicodeDecodeError:
            continue
        if text and len(text) <= 80:
            vocab_strings.append(text)
    longest = sorted(range(256, model.regular_count), key=lambda r: len(model.tokens[r]), reverse=True)[:512]
    for rank in longest:
        try:
            text = model.tokens[rank].decode("utf-8")
        except UnicodeDecodeError:
            continue
        if text and text not in vocab_strings:
            vocab_strings.append(text)
    fragments.extend(vocab_strings[:1200])

    cases: list[tuple[str, str]] = []
    lengths = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89)
    for case_index in range(count):
        mode = case_index % 12
        if mode == 0:
            # Long digit runs of varying length, with punctuation on both sides.
            n = 1 + rng.below(80)
            text = "n=" + "".join(str(rng.below(10)) for _ in range(n)) + ";"
            category = "generated-numbers"
        elif mode == 1:
            # Whitespace-heavy strings, including Unicode spaces and CR/LF.
            parts = []
            for _ in range(3 + rng.below(20)):
                parts.append(rng.choice((" ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u2003", "x", "12", ".")))
            text = "".join(parts)
            category = "generated-whitespace"
        elif mode == 2:
            # Concatenate real vocabulary strings.  This is adversarial for the
            # merge derivation because it creates adjacent-token boundaries that
            # ordinary prose may never produce.
            parts = []
            for _ in range(1 + rng.below(12)):
                if vocab_strings:
                    parts.append(vocab_strings[rng.below(len(vocab_strings))])
                parts.append(rng.choice(("", " ", "", "x")))
            text = "".join(parts)
            category = "generated-vocab-mix"
        elif mode == 3:
            # Cased words and mixed-case transitions.
            parts = []
            for _ in range(2 + rng.below(16)):
                parts.append(rng.choice(("abc", "ABC", "Abc", "aBc", "XML", "XMLabc", "abcXML", "Émile", "İstanbul", " ")))
            text = "".join(parts)
            category = "generated-case"
        else:
            n = lengths[rng.below(len(lengths))]
            text = "".join(rng.choice(fragments) for _ in range(n))
            category = "generated-mixed"
        cases.append((category, text))
    return cases


# ---------------------------------------------------------------------------
# Oracle comparison


def first_difference(want: list[int], got: list[int]) -> dict | None:
    for i, (left, right) in enumerate(zip(want, got)):
        if left != right:
            return {"index": i, "want": left, "got": right}
    if len(want) != len(got):
        i = min(len(want), len(got))
        return {
            "index": i,
            "want": want[i] if i < len(want) else None,
            "got": got[i] if i < len(got) else None,
            "lengths": [len(want), len(got)],
        }
    return None


def regex_gaps(pattern: regex.Pattern, text: str) -> list[tuple[int, int]]:
    """Return input spans not covered by consecutive leftmost regex matches."""
    gaps: list[tuple[int, int]] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            gaps.append((pos, match.start()))
        if match.end() == match.start():
            raise ValueError(f"pretokenizer regex matched the empty string at {match.start()}")
        pos = match.end()
    if pos < len(text):
        gaps.append((pos, len(text)))
    return gaps


def validate_against_oracle(
    model: TekkenModel,
    derivation: MergeDerivation,
    oracle: Tekkenizer,
    fuzz_cases: int,
    progress: bool = False,
) -> dict:
    reference = ReferenceEncoder(model, derivation)
    cases = curated_corpus() + generated_corpus(model, fuzz_cases)
    started = time.time()

    total = 0
    exact = 0
    oracle_token_total = 0
    decode_mismatches = 0
    regex_gap_cases = 0
    categories: dict[str, dict[str, int]] = {}
    mismatches: list[dict] = []

    for case_index, (category, text) in enumerate(cases):
        want = oracle.encode(text, bos=False, eos=False)
        got = reference.encode(text)
        is_exact = want == got
        total += 1
        exact += int(is_exact)
        oracle_token_total += len(want)
        stat = categories.setdefault(category, {"cases": 0, "exact": 0, "oracle_tokens": 0})
        stat["cases"] += 1
        stat["exact"] += int(is_exact)
        stat["oracle_tokens"] += len(want)

        try:
            decoded = oracle.decode(got)
        except Exception:
            decoded = None
        if decoded != text:
            decode_mismatches += 1
        if regex_gaps(reference.pattern, text):
            regex_gap_cases += 1

        if not is_exact and len(mismatches) < 12:
            mismatches.append(
                {
                    "case_index": case_index,
                    "category": category,
                    "text_repr": repr(text[:1000]),
                    "text_length": len(text),
                    "want_length": len(want),
                    "got_length": len(got),
                    "first_difference": first_difference(want, got),
                    "want_prefix": want[:80],
                    "got_prefix": got[:80],
                    "pretokens_prefix": [repr(x) for x in reference.pretokenize(text)[:40]],
                }
            )
        if progress and (case_index + 1) % 200 == 0:
            print(f"validation {case_index + 1}/{len(cases)}: exact={exact}", file=sys.stderr)

    exact_rate = exact / total if total else 0.0
    category_out = {
        name: {
            **stat,
            "exact_rate": stat["exact"] / stat["cases"] if stat["cases"] else 0.0,
        }
        for name, stat in sorted(categories.items())
    }
    token_inventory = validate_token_inventory(model, derivation, oracle)
    return {
        "oracle": "mistral_common.tokens.tokenizers.tekken.Tekkenizer (mistral-common 1.13.1)",
        "comparison": "Tekkenizer.encode(text, bos=False, eos=False) vs extracted regex+merge encoder",
        "cases": total,
        "exact_cases": exact,
        "mismatched_cases": total - exact,
        "exact_match_rate": exact_rate,
        "oracle_tokens": oracle_token_total,
        "decode_mismatches": decode_mismatches,
        "regex_gap_cases": regex_gap_cases,
        "categories": category_out,
        "mismatch_examples": mismatches,
        "token_inventory": token_inventory,
        "elapsed_seconds": time.time() - started,
    }


def validate_token_inventory(model: TekkenModel, derivation: MergeDerivation, oracle: Tekkenizer) -> dict:
    """Exhaustively encode every valid-UTF-8 vocabulary entry as standalone text.

    This is an inventory property, separate from the corpus exact-match test.
    A token can fail to be produced as one id when the pretokenizer splits its
    text before BPE starts; that does not imply an oracle mismatch.  Entries
    whose bytes are not valid UTF-8 cannot be standalone Python/oracle input,
    but they can still occur inside a longer UTF-8 piece.
    """
    reference = ReferenceEncoder(model, derivation)
    offset = model.regular_id_offset
    valid_utf8 = 0
    invalid_utf8 = 0
    exact_ids = 0
    single_token = 0
    exact_but_split = 0
    id_mismatches = 0
    decode_roundtrips = 0
    invalid_examples: list[dict] = []
    split_examples: list[dict] = []
    mismatch_examples: list[dict] = []

    for rank in range(256, model.regular_count):
        raw = model.tokens[rank]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            invalid_utf8 += 1
            if len(invalid_examples) < 24:
                invalid_examples.append({"rank": rank, "hex": raw.hex(), "byte_length": len(raw)})
            continue

        valid_utf8 += 1
        want = oracle.encode(text, bos=False, eos=False)
        got = reference.encode(text)
        ids_exact = want == got
        exact_ids += int(ids_exact)
        if got == [rank + offset]:
            single_token += 1
        elif ids_exact:
            exact_but_split += 1
            if len(split_examples) < 24:
                split_examples.append(
                    {
                        "rank": rank,
                        "id": rank + offset,
                        "text_repr": repr(text),
                        "hex": raw.hex(),
                        "ids": got,
                        "pretokens": [repr(x) for x in reference.pretokenize(text)],
                    }
                )
        if not ids_exact:
            id_mismatches += 1
            if len(mismatch_examples) < 12:
                mismatch_examples.append(
                    {
                        "rank": rank,
                        "id": rank + offset,
                        "text_repr": repr(text),
                        "want": want,
                        "got": got,
                        "first_difference": first_difference(want, got),
                    }
                )
        if oracle.decode(got) == text:
            decode_roundtrips += 1

    return {
        "multi_byte_regular_tokens": model.regular_count - 256,
        "valid_utf8_tokens": valid_utf8,
        "invalid_utf8_tokens": invalid_utf8,
        "valid_utf8_exact_id_sequences": exact_ids,
        "valid_utf8_single_token_roundtrips": single_token,
        "valid_utf8_exact_but_pretokenizer_split": exact_but_split,
        "valid_utf8_id_mismatches": id_mismatches,
        "valid_utf8_decode_roundtrips": decode_roundtrips,
        "invalid_utf8_examples": invalid_examples,
        "pretokenizer_split_examples": split_examples,
        "id_mismatch_examples": mismatch_examples,
    }


# ---------------------------------------------------------------------------
# Artifact writers


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def important_specials(specials: tuple[SpecialToken, ...]) -> dict[str, dict]:
    names = (
        "<unk>", "<s>", "</s>", "<pad>",
        "[INST]", "[/INST]",
        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[TOOL_CONTENT]",
        "[ARGS]", "[CALL_ID]",
        "[IMG]", "[IMG_BREAK]", "[IMG_END]",
        "[PREFIX]", "[MIDDLE]", "[SUFFIX]",
        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[AUDIO]", "[BEGIN_AUDIO]",
        "[THINK]", "[/THINK]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    )
    by_text = {special.text: special for special in specials}
    return {
        name: {
            "id": by_text[name].rank,
            "rank": by_text[name].rank,
            "is_control": by_text[name].is_control,
            "token_type": by_text[name].token_type,
        }
        for name in names
        if name in by_text
    }


def build_artifacts(model: TekkenModel, derivation: MergeDerivation) -> tuple[dict, str, list[int], dict]:
    """Build vocab.json, merges.txt, token_type.json, and specials.json content."""
    offset = model.regular_id_offset
    keys_by_id: list[str | None] = [None] * model.vocab_size
    token_types = [1] * model.vocab_size

    for special in model.specials:
        keys_by_id[special.rank] = special.text
        token_types[special.rank] = special.token_type
    for rank, piece in enumerate(model.tokens):
        model_id = rank + offset
        keys_by_id[model_id] = spell(piece)

    missing = [i for i, key in enumerate(keys_by_id) if key is None]
    if missing:
        raise ValueError(f"vocab layout has {len(missing)} missing ids, first {missing[:10]}")
    if len(set(keys_by_id)) != model.vocab_size:
        raise ValueError("vocab.json keys are not unique after byte-alphabet spelling")

    vocab = {key: model_id for model_id, key in enumerate(keys_by_id) if key is not None}
    merges = "".join(
        f"{spell(model.tokens[rule.left])} {spell(model.tokens[rule.right])}\n"
        for rule in derivation.merge_rules
    )
    specials_json = {
        "format": "nemochonk-tekken-specials-v1",
        "source": str(model.path),
        "tekken_version": model.version,
        "vocab_size": model.vocab_size,
        "regular_token_count": model.regular_count,
        "special_token_count": model.num_special_tokens,
        "regular_id_offset": offset,
        "id_layout": "special rank s is model id s; regular rank r is model id r + regular_id_offset",
        "pretokenizer_pattern": model.pattern,
        "important": important_specials(model.specials),
        "specials": [
            {
                "id": special.rank,
                "rank": special.rank,
                "token": special.text,
                "is_control": special.is_control,
                "token_type": special.token_type,
            }
            for special in model.specials
        ],
    }
    return vocab, merges, token_types, specials_json


def write_artifacts(
    out_dir: Path,
    model: TekkenModel,
    derivation: MergeDerivation,
    validation: dict | None,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab, merges, token_types, specials_json = build_artifacts(model, derivation)

    vocab_payload = json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    merges_payload = merges.encode("utf-8")
    token_type_payload = json.dumps(token_types, separators=(",", ":")).encode("utf-8")
    specials_payload = json.dumps(specials_json, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"

    write_bytes_atomic(out_dir / "vocab.json", vocab_payload)
    write_bytes_atomic(out_dir / "merges.txt", merges_payload)
    write_bytes_atomic(out_dir / "token_type.json", token_type_payload)
    write_bytes_atomic(out_dir / "specials.json", specials_payload)
    sizes = {
        "vocab.json": len(vocab_payload),
        "merges.txt": len(merges_payload),
        "token_type.json": len(token_type_payload),
        "specials.json": len(specials_payload),
    }
    if validation is not None:
        validation_payload = json.dumps(validation, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        write_bytes_atomic(out_dir / "validation.json", validation_payload)
        sizes["validation.json"] = len(validation_payload)
    return sizes


def verify_written_artifacts(out_dir: Path, model: TekkenModel, derivation: MergeDerivation) -> dict:
    """Read the written files back and verify their byte-level layout exactly."""
    vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
    if len(vocab) != model.vocab_size or len(set(vocab.values())) != model.vocab_size:
        raise ValueError("written vocab.json does not contain each model id exactly once")
    key_by_id: list[str | None] = [None] * model.vocab_size
    for key, model_id in vocab.items():
        if not 0 <= model_id < model.vocab_size or key_by_id[model_id] is not None:
            raise ValueError("written vocab.json has a duplicate or out-of-range id")
        key_by_id[model_id] = key

    char_to_byte = {char: byte for byte, char in BYTE_TO_CHAR.items()}

    def unspell(key: str) -> bytes:
        try:
            return bytes(char_to_byte[char] for char in key)
        except KeyError as exc:
            raise ValueError(f"written vocab.json key is outside the byte alphabet: {key!r}") from exc

    for special in model.specials:
        if key_by_id[special.rank] != special.text:
            raise ValueError(f"written vocab.json special id {special.rank} is incorrect")
    for rank, piece in enumerate(model.tokens):
        key = key_by_id[rank + model.regular_id_offset]
        if key is None or unspell(key) != piece:
            raise ValueError(f"written vocab.json regular rank {rank} does not unspell to its bytes")

    merge_lines = (out_dir / "merges.txt").read_bytes().decode("utf-8").splitlines()
    if len(merge_lines) != len(derivation.merge_rules):
        raise ValueError("written merges.txt has the wrong line count")
    for index, (line, rule) in enumerate(zip(merge_lines, derivation.merge_rules)):
        expected = f"{spell(model.tokens[rule.left])} {spell(model.tokens[rule.right])}"
        if line != expected:
            raise ValueError(f"written merges.txt line {index} differs from the derived canonical merge")
        if rule.rank != 256 + index:
            raise ValueError(f"written merges.txt line {index} is not result rank {256 + index}")

    token_types = json.loads((out_dir / "token_type.json").read_text(encoding="utf-8"))
    expected_types = [1] * model.vocab_size
    for special in model.specials:
        expected_types[special.rank] = special.token_type
    if token_types != expected_types:
        raise ValueError("written token_type.json differs from the special/normal layout")

    specials_json = json.loads((out_dir / "specials.json").read_text(encoding="utf-8"))
    if specials_json.get("special_token_count") != model.num_special_tokens:
        raise ValueError("written specials.json has the wrong special count")
    if specials_json.get("pretokenizer_pattern") != model.pattern:
        raise ValueError("written specials.json does not preserve the exact pretokenizer pattern")
    if len(specials_json.get("specials", [])) != model.num_special_tokens:
        raise ValueError("written specials.json does not contain every special token")

    return {
        "status": "ok",
        "vocab_entries": len(vocab),
        "merge_lines": len(merge_lines),
        "token_types": len(token_types),
        "specials": model.num_special_tokens,
    }


# ---------------------------------------------------------------------------
# Command line


def summarize_model(model: TekkenModel, derivation: MergeDerivation) -> dict:
    lengths = [len(piece) for piece in model.tokens]
    named_specials = sum(1 for special in model.specials if not special.text.startswith("<SPECIAL_"))
    return {
        "input": str(model.path),
        "tekken_version": model.version,
        "regular_tokens": model.regular_count,
        "special_tokens": model.num_special_tokens,
        "vocab_size": model.vocab_size,
        "regular_id_offset": model.regular_id_offset,
        "merge_count": len(derivation.merge_rules),
        "multi_byte_tokens": model.regular_count - 256,
        "tokens_with_multiple_lower_splits": derivation.multi_lower_split_tokens,
        "tokens_with_one_lower_split": derivation.single_lower_split_tokens,
        "tokens_with_no_valid_split": derivation.no_valid_split_tokens,
        "tokens_with_valid_but_no_lower_split": derivation.valid_no_lower_split_tokens,
        "all_valid_split_count_diagnostic": derivation.all_valid_split_count,
        "max_lower_splits_for_one_token": derivation.max_lower_splits,
        "max_token_bytes": max(lengths),
        "mean_token_bytes": sum(lengths) / len(lengths),
        "named_special_tokens": named_specials,
        "filler_special_tokens": model.num_special_tokens - named_specials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="tekken.json input path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="artifact output directory")
    parser.add_argument("--fuzz-cases", type=int, default=DEFAULT_FUZZ_CASES, help="deterministic generated validation cases")
    parser.add_argument("--skip-validation", action="store_true", help="derive/write without oracle validation")
    parser.add_argument("--progress", action="store_true", help="print validation progress to stderr")
    parser.add_argument("--min-exact", type=float, default=0.999, help="required exact-case match rate")
    args = parser.parse_args(argv)

    started = time.time()
    model = load_tekken(args.input)
    derivation = derive_merges(model)
    validate_merge_implementations(derivation, model)

    validation = None
    oracle_ok = True
    if not args.skip_validation:
        oracle = Tekkenizer.from_file(str(args.input))
        validation = validate_against_oracle(model, derivation, oracle, args.fuzz_cases, progress=args.progress)
        oracle_ok = validation["exact_match_rate"] >= args.min_exact

    sizes = write_artifacts(args.out, model, derivation, validation)
    artifact_verification = verify_written_artifacts(args.out, model, derivation)
    summary = {
        "status": "ok" if oracle_ok else "validation_below_threshold",
        "model": summarize_model(model, derivation),
        "artifacts": {name: {"path": str(args.out / name), "bytes": size} for name, size in sorted(sizes.items())},
        "artifact_verification": artifact_verification,
        "validation": validation,
        "elapsed_seconds": time.time() - started,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if oracle_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
