# EXL3-on-upstream port design (2026-12-19)

Mission: upstream v0.9.0 mistral5 must serve the type-166 EXL3 experts pack — the migration is conditional on it
(user directive: memory density is the point — more context, less RAM, no SSD spill).

## Gap analysis findings (the scope collapsed)

1. **Type 166 is upstream's own standard type** — `kExl3TypeBase=160`, so 166 = K=3 EXL3 mul1. Not a fork invention.
2. **The blob bytes are upstream-native** — the fork's converter applied the identical tile transpose
   `(kt,nt,words)->(nt,kt,words)` that upstream's `tools/convert/exl3_checkpoint.py:97` applies. Blobs can splice verbatim.
3. **CPU kernels byte-identical** fork vs upstream (exl3_avx2/avx512 zero diff lines). CPU expert pool needs no kernel work.
4. **Upstream core already implements the relu² gateless activation** — `native_fmt_gateless`: `h = relu(cap tanh(u/cap))^2`,
   same semantics as the fork (cap 16; bf16 rounding after tanh to verify at parity time — fork notes say load-bearing).
5. **Upstream shared CUDA kernels already dispatch EXL3** — `native_expert_layout()` in iq_kernels.cu routes exl3-family
   types to `exl3_expert_layout` (line 299); `native_expert_gateless` first-class.
6. **Upstream mistral5 hardcodes MXFP4 (type 39) at exactly 5 seams**:
   - `experts.cpp:340` (tier/CPU layout), `peer_direct.cpp:333` (peer), `prompt.cpp:322` (prompt, uses kTypeMxfp4),
     `session.cpp:66` (scratch sizing), `session_forward.cpp:300` (decode_own)
   - The pack loader already reads per-layer types from experts.layout (pack.cpp:160) — wiring is type-driven already,
     the hardcodes are the only gaps.
7. **Pack metadata diverged**: tokenizer config format (fork tekken-custom vs upstream ggml-ish), arch string
   ('nemochonk' vs 'mistral5'), tensor index conventions. In-place patching futile — repack is the path.
8. **The upstream MXFP4 pack is already upstream-native everything** (tokenizer, dense, gguf index, dflash2 section,
   meta) — the ideal splice base.
9. **MTP experts**: fork EXL3 pack keeps MTP experts MXFP4 in `mtp/experts` sections; the upstream MXFP4 pack has NO
   mtp/* sections (upstream MTP handles experts differently — resolve empirically during splice).
10. Fork's custom GPU relu2 kernels (exl3_moe_relu2_batch/grouped/gb, ~300 lines in shared exl3 files) are performance
    variants — upstream's generic EXL3 grouped path may suffice. Measure first, port later only if needed.

## Plan

### Phase 1 — pack production (splice tool)
`tools/convert/mistral5_exl3_splice.py` (or extend dflash2_attach pattern):
- base: `C:\models\basalt-upstream\Mistral-5-Nano-Preview-MXFP4.basalt` (upstream-native everything)
- copy every section except `experts`/`experts.layout`
- `experts`: type-166 blobs from the fork pack, byte-verbatim, same layer order (verify layer ordering matches:
  fork labels by engine block index 3,4,5,...,37 — upstream ordering TBD)
- `experts.layout`: regenerated lines `layer 166 166 offset 2379008` with correct offsets
- verify: upstream --verify flow + load test

### Phase 2 — runtime wiring (5 seams)
- Replace hardcoded `native_expert_layout(39, 39, ...)` with pack-layer types (uniform fast path when all layers agree)
- experts.cpp/peer/prompt/session/session_forward — same pattern each
- Validate type-166 dispatch hits the exl3 path in native_expert_layout

### Phase 3 — validation
- exl3 parity: CPU vs GPU expert outputs on real blobs (upstream has exl3_cpu_parity test infra)
- end-to-end: greedy identity spot-check vs fork production answers; GSM8K quick slice
- perf: decode tok/s, prefill tok/s, expert hit rates — vs fork (104.5/412) and vs upstream-MXFP4 (126/801)
- watch: bf16-after-tanh rounding parity note

### Phase 4 — production swap + prefill program (separate track)

## Evidence anchors
- fork blob contract: `D:\nemochonk-work\exl3-work\convert\BLOB-LAYOUT.md` (authoritative byte layout)
- fork conversion report: `D:\nemochonk-work\exl3-work\convert\CONVERSION-REPORT.md`
- turboderp artifact sc_3.12bpw was deleted in cleanup; re-downloadable from HF if ever needed — NOT needed for splice
  (blobs extract from the existing pack, already in final byte order)
