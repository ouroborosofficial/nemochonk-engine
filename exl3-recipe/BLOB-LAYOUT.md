# NemoChonk EXL3 routed-expert blob layout (`nemochonk-exl3-nongated-v1`)

This document is the authoritative byte layout of one routed-expert blob in the
`experts` and `mtp/experts` sections produced by `convert_exl3_pack.py` from
turboderp's `sc_3.12bpw` EXL3 artifact.

## Scope and geometry

NemoChonk routed experts are **non-gated**:

- `w1` / up projection: 768 inputs -> 4096 outputs
- `w2` / down projection: 4096 inputs -> 768 outputs
- there is no `w3` / gate matrix
- 512 experts per MoE layer
- trunk: 28 MoE layers, labelled by engine block index
  `3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37`
- MTP: one MoE layer, layout label `0`

The user's phrase "29 MoE layers" is the 28 trunk layers **plus** the one shared
MTP MoE layer.  The trunk `experts` section itself has 28 layers.

Every expert matrix in this artifact is fixed-rate EXL3/mul1 at exactly 3 bits
per weight:

- trellis dtype: little-endian bitwise int16 storage
- trellis tile: 16 x 16 values, 48 uint16 words = 96 bytes at K=3
- `suh`, `svh`: fp16 vectors
- `mul1`: int32 scalar bit pattern `0x83dcd12d` (the mul1 codebook marker)
- engine type id: `160 + 2*K = 166`, written as both `gu_type` and `d_type` in
  the v5-shaped layout table.  In the NemoChonk non-gated interpretation,
  `gu_type` describes `w1(up)`; there is no gate.

## Blob size and alignment

One expert blob is exactly:

```text
BLOB_BYTES = 2,379,008 = 0x244d00
```

`BLOB_BYTES` is a multiple of 256.  The experts sections themselves begin at
the pack format's 2 MiB section alignment, and every layer/expert stride is a
multiple of 256, so every blob and both trellis matrices are 256-byte aligned
in the file.  This is the DMA-friendly property the streaming tier needs.

Within a layer, expert `e` begins at:

```text
layer.offset + e * 2,379,008
```

The layout tables keep the current pack's v5 line shape:

```text
<layer-label> 166 166 <layer-offset> 2379008
```

The header comment is annotated with `nemochonk-exl3-nongated-v1`.  The numeric
schema remains v5 because the layer table is still fixed-stride and all
constants needed by the engine are in these five columns plus the header.

## Byte map of one blob

All offsets are byte offsets from the blob start.  Sizes are decimal bytes.
"Output-major" is defined in the next section.

| offset decimal | offset hex | size | contents |
|---:|---:|---:|---|
| 0 | `0x000000` | 1,179,648 | `w1.trellis`, output-major tile order |
| 1,179,648 | `0x120000` | 1,179,648 | `w2.trellis`, output-major tile order |
| 2,359,296 | `0x240000` | 4 | `w1.mul1`, original little-endian int32 bit pattern |
| 2,359,300 | `0x240004` | 4 | `w2.mul1`, original little-endian int32 bit pattern |
| 2,359,304 | `0x240008` | 120 | fixed blob descriptor, format below |
| 2,359,424 | `0x240080` | 128 | zero padding |
| 2,359,552 | `0x240100` | 1,536 | `w1.suh`, fp16[768] |
| 2,361,088 | `0x240700` | 8,192 | `w1.svh`, fp16[4096] |
| 2,369,280 | `0x242700` | 8,192 | `w2.suh`, fp16[4096] |
| 2,377,472 | `0x244700` | 1,536 | `w2.svh`, fp16[768] |
| 2,379,008 | `0x244d00` | — | end of blob |

Named constants for kernel code:

```text
W1_TRELLIS_OFF   = 0         = 0x000000
W2_TRELLIS_OFF   = 1,179,648 = 0x120000
TRELLIS_BYTES    = 1,179,648 = 0x120000
W1_MUL1_OFF      = 2,359,296 = 0x240000
W2_MUL1_OFF      = 2,359,300 = 0x240004
DESCRIPTOR_OFF   = 2,359,304 = 0x240008
DESCRIPTOR_BYTES = 120       = 0x78
VECTOR_TAIL_OFF  = 2,359,552 = 0x240100
VECTOR_TAIL_BYTES = 19,456   = 0x4c00
W1_SUH_OFF       = 2,359,552 = 0x240100
W1_SVH_OFF       = 2,361,088 = 0x240700
W2_SUH_OFF       = 2,369,280 = 0x242700
W2_SVH_OFF       = 2,377,472 = 0x244700
BLOB_BYTES       = 2,379,008 = 0x244d00
```

The fp16 vector tail is exactly the final 19,456 bytes of the blob, in the
order `w1.suh, w1.svh, w2.suh, w2.svh`.  This is the non-gated reduction of
Basalt's existing EXL3 expert-vector order (`suh, svh` per matrix).  Placing
the descriptor before the padding keeps this vector tail contiguous and at the
end, while giving the blob a self-checking identity at zero byte-cost: the
descriptor and padding occupy otherwise unused alignment slack.

## Trellis tile ordering

The safetensors artifact stores each matrix as input-major tiles:

```text
w1.trellis shape (KT=48,  NT=256, words=48)
w2.trellis shape (KT=256, NT=48,  words=48)
```

where logical tile `(kt, nt)` covers a 16-input by 16-output tile and is at
source tile index `kt * NT + nt`.  Each tile is 48 int16 words = 96 bytes.
The signedness of the int16 storage is irrelevant; the contents are bitwise
trellis words.

The blob stores **output-major** tiles, matching Basalt's existing EXL3 expert
convention (`tools/convert/exl3_checkpoint.py` and
`include/basalt/kernels/cpu/exl3_cpu.hpp`):

```text
blob tile index = nt * KT + kt
```

Equivalently, the conversion is a tile-level transpose of the first two axes:
`transpose(1, 0, 2)` followed by C-order bytes.  The bytes inside each 96-byte
tile are **not** reordered, bit-shifted, repacked, or otherwise modified.  This
is a byte transcode at whole-tile granularity, not a requantization.

A consumer using `exl3_dq.py`, which expects the artifact's logical
input-major `(KT, NT, words)` layout, must first inverse-transpose the blob
tiles.  The pack validator does exactly that and compares both raw bytes and
full dequantizations against the source shards.

## Fixed blob descriptor

At `DESCRIPTOR_OFF` are exactly 120 bytes, little-endian, with C/Python shape:

```python
struct.Struct("<8s28I")
```

The 8-byte magic is ASCII `NCEXLB01`.  The 28 uint32 fields are:

| field | meaning | value / notes |
|---:|---|---|
| 0 | descriptor format version | 1 |
| 1 | descriptor byte size | 120 |
| 2 | blob byte size | 2,379,008 |
| 3 | required alignment | 256 |
| 4 | `w1` type id | 166 |
| 5 | `w2` type id | 166 |
| 6 | `w1` rate in half-bit units | 6 |
| 7 | `w2` rate in half-bit units | 6 |
| 8 | latent/input width | 768 |
| 9 | expert feed-forward width | 4096 |
| 10 | experts per layer | 512 |
| 11 | layer label | engine block for trunk, 0 for MTP |
| 12 | expert index | 0..511 |
| 13 | section kind | 0 = trunk `experts`, 1 = `mtp/experts` |
| 14 | flags | bit 0 set = output-major trellis tiles; other bits zero |
| 15 | `w1.trellis` offset | 0 |
| 16 | `w2.trellis` offset | 1,179,648 |
| 17 | vector-tail offset | 2,359,552 |
| 18 | `w1.suh` offset | 2,359,552 |
| 19 | `w1.svh` offset | 2,361,088 |
| 20 | `w2.suh` offset | 2,369,280 |
| 21 | `w2.svh` offset | 2,377,472 |
| 22 | `w1.mul1` offset | 2,359,296 |
| 23 | `w2.mul1` offset | 2,359,300 |
| 24 | descriptor offset | 2,359,304 |
| 25 | `w1.mul1` value as uint32 | `0x83dcd12d` |
| 26 | `w2.mul1` value as uint32 | `0x83dcd12d` |
| 27 | descriptor CRC32 | CRC32 of descriptor bytes `[0,116)`, stored unsigned |

The descriptor is redundant for a fixed-layout kernel: every geometry constant
can be compiled in or read once from metadata.  Its purpose is forensic and
validation-oriented: it proves which layer/expert a streamed blob was written
for and catches offset or ordering mistakes without dequantizing anything.

## Layout-table sizes

Trunk:

```text
28 layers * 512 experts/layer * 2,379,008 bytes/expert
= 34,105,458,688 bytes
= 31.76318359375 GiB
```

MTP:

```text
1 layer * 512 experts * 2,379,008 bytes/expert
= 1,218,052,096 bytes
= 1.1343994140625 GiB
```

## Current-engine compatibility warning

The current NemoChonk `pack.cpp` accepts only ggml expert types and computes
expected blob sizes with the q3k2k/MXFP4 row formulas.  It will not load type
166 blobs before the planned kernel/pack-port mission.  This is intentional:
type 166 is Basalt's established EXL3 mul1 type-id family, while the exact
non-gated up/down blob interpretation documented here is the new
`nemochonk-exl3-nongated-v1` variant.
