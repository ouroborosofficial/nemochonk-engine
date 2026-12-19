// src/models/nemochonk/adapter.cpp - NemoChonk ModelAdapter registration, flags, tool form, and token names.
#include "models/nemochonk/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/model.hpp"

namespace basalt::models::nemochonk {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "nemochonk"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemoModel>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral"}; }

    // Mistral's tool calls (mistral-common instruct format): [TOOL_CALLS] then a JSON array of
    // {"name": N, "arguments": {...}} objects.  The grammar form is best-effort over the JSON shape; the serving
    // dialect (serve/models/nemochonk.py) owns the exact rendering, a Tier-3 item beside the chat template.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS][";
        f.call_close = "]";
        f.fn_open = "{\"name\": \"";
        f.fn_mid = "\", \"arguments\": ";
        f.fn_close = "}";
        f.json_args = true;
        f.sorted_args = true;
        f.calls_share_block = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"tekken", pretok_tekken}; }

    // one card in the skeleton: gpu-mode peer arrives with the expert tier's opening (the lane K2 integration)
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    int max_slots() const override { return 8; }   // up to 8 concurrent slots (--serve --max-running N)
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { NemoModel::plan_memory(ask, out); }

    model::KvFormats kv_formats() const override { return {{"q4"}, {"fp8"}, {"bf16"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt nemochonk")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        if (o.max_context == program::kDefaultContext) o.max_context = 262144;
        // Native 1-layer repeated MTP drafter (depth 3 -> --spec 4 default, up to --spec 8).
        // Pass --spec 0 to disable speculative decoding.
        if (!o.spec_given) o.spec = 8;
        else if (o.spec == 1) o.spec = 0;
        else if (o.spec > 8) o.spec = 8;
        return std::nullopt;
    }

    model::TokenNames token_names() const override {
        // Mistral format: <s>/</s> bracket the conversation, [INST] opens a user turn, [/INST] closes it and opens
        // the reply; there are no role words at all
        return {{"</s>"}, "[INST]", "[IMG]", "", "", ""};
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::nemochonk
