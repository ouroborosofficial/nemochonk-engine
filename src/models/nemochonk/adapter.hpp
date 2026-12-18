// src/models/nemochonk/adapter.hpp - the NemoChonk adapter factory and pre-tokenizer entry point.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace basalt::models::nemochonk {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// The tekken (Mistral v15) pre-tokenizer: the text split into the pieces BPE merges, by hand after the regex of
/// the pack's tokenizer/specials.json:
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
///   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
///   | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
///   |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::models::nemochonk
