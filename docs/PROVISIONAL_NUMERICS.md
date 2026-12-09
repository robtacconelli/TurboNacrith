# Provisional integer numerics (`prov-0.2`)

History: `prov-0.1` used int8 per-token activations (W8A8). `prov-0.2` switches every GEMM input to int16 per token (W8A16),
following the quality study's interim result. The W8A8 GEMM path is kept for tests (`a8` flag).

This is the integer scheme the prototype uses until `docs/NUMERICS.md`, the result of the quality study, is ready.
It shows that a fully integer forward pass is feasible and gives identical results on every backend. It is not tuned for quality.
The definitive implementation is `crates/tn-model/src/ints.rs` (CPU). The WGSL kernels in `crates/tn-gpu/src/shaders/` mirror it.
If this document and the code disagree, the code is right.

## Number formats

| quantity | format |
| --- | --- |
| weights (q, k, v, o, gate, up, down, embedding / tied head) | int8, symmetric per output row: `q = round(w*127/max|w|)`, scale `max|w|/127` |
| RMSNorm gamma | integers with \|g\| <= 32767, one scale per tensor |
| scales | `Dy` = m * 2^e, m in [2^31, 2^32) or 0, a tiny software float with a truncating multiply |
| residual stream | i32, value = R / 2^14 (saturating adds; float max seen on alice is about 19,800, which leaves 6.6x headroom) |
| q/k/v, gate/up outputs, attention output | i32, value = x / 2^16 |
| GEMM inputs | int16 per row (per token), `q = round(32767 a/am)` after rounding the row max to <= 2^16, `Dy` scale. On the GPU they are stored as two packed int8 planes (see below) |
| q, K cache, V cache | int8 per (token, head) with a `Dy` scale |
| attention scores | i32, log2 units, Q10 (1/sqrt(64) and log2(e) are folded into the q scale) |
| logits, output log-probs | i32, log2 units, Q16 (output = log2 p * 65536) |

All scales come from exact IEEE f64 basic operations on the BF16 values when the model is loaded, which gives the same bits on every platform.
The model hash (`tn info`) fingerprints every integer the model uses.

## Operations

- **requantization** `apply(acc, d, F) = round(acc * d.m * 2^(d.e+F))`, round half away from zero, saturating to +-(2^31-1). It uses a 32x32->64 product (emulated in WGSL).
- **GEMM (W8A16)**: `acc = sum w*x` exactly, as an i64. The CPU uses vpmaddwd lanes in i32 (each lane sums at most K/16 pairs of size <= 2^23, which is exact for K <= 2048) and then widens to i64.
  The GPU splits each int16 into `hi = x >> 8` and `lo = (x & 255) - 128`, both signed int8, so `x = 256 hi + lo + 128`.
  Then `sum w x = 256 sum(w hi) + sum(w lo) + 128 sum(w)`: two `dot4I8Packed` per word plus a precomputed per-row weight sum. The i32 partials are exact (<= K*127*128) and are combined in an emulated i64.
  Output `apply64(acc, xs[row]*ws[col], F)`. For o_proj and down_proj the result is added to the residual.
- **RMSNorm + quantization**: shift R so that max|R| < 2^15, then `ss = sum R'^2` (u64), `t = R' * gamma_int`. The int8 values are `round(127 t / max|t|)`. The rsqrt only enters the row scale `gamma_scale * rsqrt(ss/576 * 2^(2k-28) + eps) * max|t| / 127`. rsqrt and reciprocal use 6 fixed Newton steps in Q29.
- **RoPE**: Q15 (cos, sin) table per absolute position. Each head vector is shifted to < 2^15 and rotated in i32 (no overflow possible), then quantized to int8 per head.
- **attention** (per query, head; keys `pos-W+1..pos` of the same sequence):
  1. score `apply(dot(q,k), qs*ks, 10)`
  2. `p = LUT1024[d & 1023] >> (d >> 10)` with `d = max - score` (Q16 weights)
  3. fold the per-key V scale: `w = rsr(p * m_v, 32 + emax - e_v)`
  4. `o = apply64(sum w*v (exact i64), 2^(emax+32) / sum p, 16)`
- **SiLU**: 2049-entry Q16 table on [-16, 16] (step 1/64) with linear interpolation. The input is passed through above 16 and gives 0 below -16. `silu(g)*u` is computed after shifting both factors to < 2^15, then quantized per row.
- **log-softmax over the vocab**: `S = sum LUT4096_Q30[(d>>4)&4095] >> (d>>16)` (u64), `log2 S` from clz plus a 4097-entry table with interpolation. Output `l - lmax - log2(S/2^30)`.

## Tables

The exp2, log2, SiLU and RoPE tables are generated when the model is loaded, by `tn-model/src/detmath.rs`. That code uses only + - * / and exact bit operations, never the platform libm, so the tables are identical on every OS and compiler (`tn info` prints their hash).

## Quality (sanity check only, alice29 first 513 positions, BOS + 512 tokens, vs the float64 reference)

| | float64 reference | prov-0.1 (W8A8) | prov-0.2 (W8A16) |
| --- | --- | --- | --- |
| cross-entropy, bits/token | 3.7981 | 3.8803 (+2.2%) | 3.8061 (+0.21%) |
| top-1 agreement | | 85.8% | 94.4% |
| mean KL(ref ‖ int), nats | | 0.048 | 0.0074 |

The remaining loss is probably from int8 q/k/v and the table resolutions.
The quality study decides the final scheme.

## Things to replace when NUMERICS.md lands

These are all confined to `ints.rs` (row operations) and the matching row kernels (rmsnorm, rowquant, swiglu, qkv_post, attention, logsoftmax):
- the exact int16 quantization and accumulation rule pinned by NUMERICS.md;
- int8 q/k/v and K/V cache (the study's attention results are pending);
- the exp, SiLU and log tables and their resolutions;
- the K/V format;
- the output format the coder needs (log-probs now; integer frequencies later).
