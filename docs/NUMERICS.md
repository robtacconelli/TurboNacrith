# TurboNacrith numerics: integer-only forward pass (SmolLM2-135M)

This document has three parts:
- **numerics-1 (frozen)**: the arithmetic of format version 1, normative and complete enough for a second
  implementation.
- **Draft only, no promise**: the options of `numerics-1-draft` (int16 attention, the adaptive head), which format
  version 0 files may use.
- **History: the integer study**: the study that chose the scheme. Non-normative; where it differs from numerics-1,
  numerics-1 holds.

## Why integers
Integer addition is associative. If every value that can influence the coded probabilities is an integer, and
every rounding step is defined, then any reduction order, tiling, GPU vendor, driver or CPU produces the
same bits. No floating point is used anywhere in the forward pass, the softmax or the CDF. Floating point is used only
at load time, on the CPU, with the operations listed in "Load time".

## numerics-1 (frozen)

This section defines `numerics-1`, the arithmetic of format version 1. It is frozen: any change to a value it
produces needs a new numerics version (FORMAT.md, "Versioning and compatibility guarantee").

The reference implementation is `crates/tn-model/src/` (`ints.rs`, `quant.rs`, `tables.rs`, `detmath.rs`) and the
forward pass in `crates/tn-cpu/src/lib.rs` (the `cpu-scalar` path). The text below writes that code out so that a
second implementation can be built from it. If the text and the code disagree, the code is normative and the text is
wrong. The pinned values at the end of this section decide whether an implementation agrees.

### Scope

- Model: SmolLM2-135M at the revision pinned in the file header (FORMAT.md). 30 layers, hidden size 576, 9 query heads
  and 3 key/value heads of 64 channels, MLP size 1536, vocabulary 49152, `rope_theta` 100000, embedding tied to the
  output head.
- Attention `att8`: int8 Q, K and V, 16-bit attention probabilities.
- Window W = 2048 keys, S = 4 attention sinks, sink rule A (below).
- No adaptive head: the coded distribution is the CDF of the model's logits.
- A stream is evaluated from position 0 (which holds the BOS token, FORMAT.md). A stream has at most 2^24 tokens, so
  positions are below 2^24.

`numerics-1-draft` (int16 attention, other windows, the adaptive head) is described in "Draft only, no promise".

### Integer conventions

- Integers are two's complement. `>>` on a signed value is an arithmetic shift (rounds toward minus infinity).
  `u64`, `i64` etc. name the width an intermediate needs; nothing overflows unless saturation is stated.
- `rsr(x, k)` for unsigned x: `x` if k = 0; `(x >> k) + ((x >> (k-1)) & 1)` for 1 <= k <= 63, i.e.
  floor(x / 2^k + 1/2); `x >> 63` for k = 64 (as if (x >> 64) + bit 63); 0 for k >= 65.
- `bitlen(x)` = number of bits of x (0 for x = 0). `isqrt(x)` = floor(sqrt(x)), exact.
- `sat(v)` = clamp(v, -(2^31 - 1), 2^31 - 1). Note the lower bound is -(2^31 - 1), not -2^31.
- `res_add(a, b)` = clamp(a + b, -2^27, 2^27) (residual stream).

### Scales: `Dy`

Every scale is a `Dy` = (m: u32, e: i32) with value m * 2^e, where m = 0 (the value zero, written `ZERO`) or
2^31 <= m < 2^32.
- `Dy(x)` for a u32 x > 0: m = x << lz, e = -lz, with lz the number of leading zero bits of x. `Dy(0)` = ZERO.
- `a * b` (truncating): ZERO if either is ZERO. Else p = a.m * b.m (u64). If bit 63 of p is set:
  m = p >> 32, e = a.e + b.e + 32; else m = p >> 31, e = a.e + b.e + 31.
- `a << k` (times 2^k): e = a.e + k (ZERO stays ZERO).
- `recip(a)` for a != ZERO (Newton iterations in Q29): y = 3 << 28; six times
  {xy = (a.m * y) >> 32; t = 2^30 - xy, or 0 if xy > 2^30; y = (y * t) >> 29} (u64 products, y stays a u32);
  result `Dy(y) << (-29 - 32 - a.e)`.
- `2^-16` below means `Dy(1) << -16` = (2^31, -47); likewise 2^-32 = (2^31, -63).

### Applying a scale

- `rnd_mag(x, k, neg)` for a u64 magnitude x of a value v = (neg ? -x : x): 0 if k >= 65; x if k = 0; else
  q = x >> k (0 for k = 64), r = x mod 2^k, h = 2^(k-1), result q + 1 if (neg ? r > h : r >= h), else q.
  This rounds v / 2^k half up (toward plus infinity) and returns the magnitude.
- `apply_mag(neg, mag, d, f)` = sign * rnd(mag * d * 2^f), for mag <= 2^31: 0 if mag = 0 or d = ZERO. Else
  p = mag * d.m (u64) and s = -(d.e + f).
  - s <= 0: with l = -s, the magnitude is 2^31 - 1 if l >= 32 or (p >> (63 - l)) != 0, else p << l.
  - s > 0: the magnitude is rnd_mag(p, s, neg).
  - The magnitude is then limited to 2^31 - 1, and the result is -magnitude if neg, else magnitude.
- `apply(acc, d, f)` for an i32 acc = apply_mag(acc < 0, |acc|, d, f).
- `apply64(acc, d, f)` for an i64 acc: with mag = |acc|, if mag < 2^31 it is apply_mag(acc < 0, mag, d, f). Else
  sh = bitlen(mag) - 31, m32 = rnd_mag(mag, sh, acc < 0) (at most 2^31), and the result is
  apply_mag(acc < 0, m32, d << sh, f). This double rounding is part of the definition.

### Dynamic quantization of a row

Q, K, and the inputs of the linear layers are quantized per row (per token, or per token and head) with
Qmax = 127 (8 bits, r = 24) or Qmax = 32767 (16 bits, r = 16):
- amax = max |v_i| (u64). If amax = 0, every q_i = 0 and the row scale is ZERO.
- k = max(0, bitlen(amax) - r), am = rsr(amax, k), a_i = rsr(|v_i|, k).
- q_i = sign(v_i) * floor((2 * Qmax * a_i + am - [v_i < 0]) / (2 * am)) (u64 numerator). This is v_i * Qmax / amax
  rounded half up, after both are reduced by k bits.
- Row scale: `((base * Dy(am)) << k) * inv`, in that order, with inv = INV127 for 8 bits and INV32767 for 16 bits:
  - INV127 = (0x81020408, -38) = floor(2^38 / 127) * 2^-38;
  - INV32767 = (0x80010002, -46) = floor(2^46 / 32767) * 2^-46.

### Load time: the model in integers

The BF16 tensors of `model.safetensors` are widened exactly to f64. Load time uses f64 only in the steps below and
only these operations: + - * / of IEEE-754 binary64 with round to nearest even (written RN), floor, abs, max,
comparisons, exact conversions between f64 and integers, and exact multiplication by powers of two. No fused
multiply-add, no square root, no library function (exp, sin, ...). Rust evaluates f64 this way on every supported
target; 32-bit x86 without SSE2 (x87 arithmetic) is refused at compile time.

- `round_ha(x)`: t = floor(|x|); r = t + 1 if |x| - t >= 0.5, else t; result -r if x < 0, else r.
- `fx24(v)` for a positive normal f64 v (half up to 24 significant bits): let M be v's 53-bit significand (with the
  leading 1) and E its biased exponent. m24 = (M + 2^28) >> 29. If m24 = 2^24: m24 = 2^23 and e = E - 1075 + 30;
  else e = E - 1075 + 29. Result (m24 << 8, e - 8). fx24(0) = ZERO.
- `trunc32(v)` for a positive f64 v: the Dy with v's significand truncated to its top 32 bits
  (m = floor(v * 2^-e) with 2^31 <= m < 2^32).
- Linear weights and the embedding, per output row w (the vocabulary rows for the embedding):
  amax = max |w_i|. If amax = 0: q_i = 0 and the scale is ZERO. Else
  q_i = round_ha(RN(RN(w_i * 127) / amax)) as int8 (w_i * 127 is exact; |q_i| <= 127), and the row scale is
  fx24(RN(amax / 127)). The q, k, v rows form one matrix (576 + 192 + 192 rows), gate and up another
  (1536 + 1536 rows).
- The output head uses the embedding rows and their scales.
- RMSNorm gammas: g_i = floor(w_i * 4096 + 0.5) (both operations exact here). Every |g_i| < 32768.
- V scales, per layer, kv head and channel c, from the calibration amax a (below):
  s_v = fx24(RN(a / 127)), and inv_v = trunc32(RN(1 / (s_v * 2^16))), where s_v is taken as the exact f64 m * 2^e.
- Constants: eps = 168 = round(1e-5 * 2^24); log2(e) in Q16 = 94548.

**V calibration file** `data/smollm2-135m.v_amax.f64`. It is part of the definition of numerics-1 and is compiled
into the program. 46,080 bytes: 5760 = 30 * 3 * 64 IEEE-754 binary64 values, little-endian, in the order
[layer][kv head][channel] (layer slowest, channel fastest). Each is max |v| of that channel of the float model on 4094
tokens of enwik8 from byte offset 20,000,000 (no margin). SHA-256:
`6990fdbca4d2871779e3f5d6d052874734fcdd697882481a65fca0e58fea98e5`.

### Tables

The tables are built with the f64 functions of `detmath.rs`, written out below. The values are defined by these
operation sequences, not by the closed formulas next to them. Constants written 0x... are the bit patterns of
binary64 values; integers and n (n - 1) are converted to f64 exactly.

- `exp(x)`: 0 if x < -700 (x must be < 700). k = round_ha(RN(x / L)) with L = 0x3FE62E42FEFA39EF
  (ln 2 rounded; it is RN(LN2_HI + LN2_LO)). r = RN(RN(x - RN(k * LN2_HI)) - RN(k * LN2_LO)), with
  LN2_HI = 0x3FE62E42FEE00000 and LN2_LO = 0x3DEA39EF35793C76. s = 1; for i = 22, 21, ..., 1:
  s = RN(1 + RN(RN(s * r) / i)). Result s * 2^k (exact).
- `ln(x)` for a positive normal x: x = m * 2^e with 1 <= m < 2 (exact). If m > 0x3FF6A09E667F3BCD (sqrt 2 rounded):
  m = m / 2, e = e + 1. z = RN(RN(m - 1) / RN(m + 1)), z2 = RN(z * z). s = 0; for i = 41, 39, ..., 1:
  s = RN(RN(1 / i) + RN(z2 * s)). Result RN(RN(RN(RN(2 * z) * s) + RN(e * LN2_HI)) + RN(e * LN2_LO)).
- `sincos(x)`: k = round_ha(RN(x / P_HI)), r = RN(RN(x - RN(k * P_HI)) - RN(k * P_LO)), with
  P_HI = 0x401921FB54442D18 (2 pi rounded) and P_LO = 0x3CB1A62633145C07. r2 = RN(r * r).
  c = 0; for n = 40, 38, ..., 2: c = RN(1 - RN(RN(r2 / (n (n - 1))) * c)).
  s = 0; for n = 41, 39, ..., 3: s = RN(1 - RN(RN(r2 / (n (n - 1))) * s)).
  Result: sin = RN(r * s), cos = c.
- Attention exp table, i = 0..1023: `att_exp2[i] = round_ha(2^16 * exp(RN((-i / 1024) * L)))` (u32), with
  L = 0x3FE62E42FEFA39EF. Closed form: round(2^16 * 2^(-i/1024)).
- Vocabulary exp table, i = 0..4095: `voc_exp2[i] = round_ha(2^30 * exp(RN((-i / 4096) * L)))` (u32).
  Closed form: round(2^30 * 2^(-i/4096)).
- SiLU table, i = 0..2048, x = -16 + i / 64 (exact):
  `silu[i] = round_ha(RN(RN(2^16 * x) / RN(1 + exp(-x))))` (i32). Closed form: round(2^16 * x / (1 + e^-x)).
- RoPE frequencies, j = 0..31: lt = ln(100000), f_j = exp(RN(-(2j / 64) * lt)) (f_0 = 1 exactly).
- RoPE row of position p (any p >= 0): for j = 0..31, (s, c) = sincos(RN(p * f_j)),
  C_j = round_ha(2^14 * c), S_j = round_ha(2^14 * s). The row is the 64 i32 values C_0, S_0, C_1, S_1, ... .
  Engines may precompute rows for low positions and compute the others on demand (`Tables::rope_at`); the rows are the
  same either way.

Checks against the closed formulas (exact values with Python `decimal`, 60 to 70 digits):
- The three exp and SiLU tables equal the exactly rounded closed forms in every entry. The closest an exact value comes
  to a rounding boundary is 4.7e-5 (vocabulary table).
- RoPE: all positions p < 2^24, all j, cos and sin (1.07e9 entries), against round(2^14 cos(p * 100000^(-2j/64))) and
  the same for sin. 649 entries differ, by 1, all at positions >= 1,890,373: 2 in [2^20, 2^21), 26 in [2^21, 2^22),
  122 in [2^22, 2^23), 499 in [2^23, 2^24); j <= 23. Every position below 1,890,373 agrees. The first is
  p = 1,890,373, j = 1, cos: code 9633, exact 9633.5000008. Another: p = 16,284,867, j = 1, cos: code 2131,
  exact 2131.5000083. The cause is the f64 rounding in RN(p * f_j) and in the reduction: up to about 4e-5 of the
  scaled value 2^14 * cos at the largest positions.
- `tn check rope` hashes the rows of every position below 2^24 and compares the result with the pinned value (CI
  gate on every system). The full list of differing entries is kept in the project's research record.

### Forward pass of one row

Notation: X is the residual stream of the row (576 i32, Q.12). Every linear layer is an exact i64 sum
acc = sum_k x_k * w_k (int16 inputs, int8 weights; the order of the sum does not matter), followed by
`apply64(acc, s_x * s_w[j], f)` with the truncating Dy product of the row scale s_x and the weight row scale s_w[j].

1. **Embedding** of token t: X_i = res_add(0, apply(q_e[t][i], s_e[t], 12)).
2. **RMSNorm and quantization** (gamma g): ss = sum X_i^2 (u64); rms = isqrt(floor(ss / 576) + 168);
   Y_i = X_i * g_i (i64); quantize Y to 16 bits with base `recip(Dy(rms)) << -12`. Output: int16 row x and scale s_x.
3. **Q, K, V**: the qkv matrix with f = 16 gives 960 i32 values (Q.16): 9 query heads, then 3 key heads, then 3
   value heads, 64 channels each.
4. **RoPE and quantization of Q and K**, with the RoPE row (C_j, S_j) of the row's position, per head vector x:
   for i = 0..31, with a = x_i, b = x_{i+32}:
   x'_i = sat((a * C_i - b * S_i + 2^13) >> 14), x'_{i+32} = sat((b * C_i + a * S_i + 2^13) >> 14) (i64).
   Then quantize x' to 8 bits with base 2^-16. Each query head gives (q, s_q); each key head gives (k, s_k), which is
   stored with the key.
5. **V**: v_c = clamp(apply(v_c, inv_v[c], 0), -127, 127) per channel of each value head (static scale, stored
   with the key). Positions 0..S-1 also keep their K before RoPE (the 64 i32 values of step 3) and their V: these are
   the sinks.
6. **Attention**, per query head h with key/value head h / 3 (integer division), over the key set of the position
   (next subsection). For each key: score = apply64(sum_i q_i * k_i, s_q * s_k, 9) (i32 sum of 64 products; the
   exponent 9 = 12 - 3 applies the 1/8 = 1/sqrt(64)).
   - M = max score. For each key: d = M - score (u32). e = 0 if d >= 2^24; else t = (d * 94548) >> 18 (u64),
     e = att_exp2[t & 1023] >> (t >> 10), and e = 0 if t >> 10 >= 17.
   - sum = sum e (u32; at most 2048 * 2^16). P = floor((e * 2^16 + floor(sum / 2)) / sum) (u64 numerator).
   - Output channel c: apply64(sum over keys of P * v_c, s_v[c], 0).
   - The 9 head outputs (576 i32, Q.16) are quantized to 16 bits with base 2^-16.
7. **Output projection**: X_i = res_add(X_i, apply64(acc, s_x * s_w, 12)).
8. **MLP**: RMSNorm (step 2) with the second gamma, the gate/up matrix with f = 16 (gate: first 1536 values, up: the
   rest). SiLU per channel, with G the gate value: G if G >= 2^20; 0 if G <= -2^20; else u = G + 2^20,
   lo = silu[u >> 10], hi = silu[(u >> 10) + 1], silu(G) = lo + (((hi - lo) * (u & 1023) + 512) >> 10) (i32).
   H = silu(G) * up (i64), quantized to 16 bits with base 2^-32. The down matrix with
   X_i = res_add(X_i, apply64(acc, s_x * s_w, 12)).
9. Steps 2 to 8 for each of the 30 layers in order. Then the final RMSNorm (step 2, final gamma) and the output head:
   logit_j = apply64(acc, s_x * s_e[j], 16) for every vocabulary row j (Q.16, natural-log units).

### Key set: window and sinks

The query at position `pos` attends to a set of keys (the order does not matter: sums and maxima are exact):
- pos < W: the keys of positions 0..=pos, each with the K and scale computed at its own position (step 4).
- pos >= W: lo = pos + 1 - (W - S). The keys are the S sinks plus positions lo..=pos (W - S keys), W keys in all.
  Sink i (i = 0..S-1) is the K of position i kept before RoPE, rotated with the RoPE row of position lo - S + i and
  quantized as in step 4 (sink rule A), with the V of position i. Positions S..lo-1 are not attended.
- Example, W = 2048, S = 4: at pos = 2048, lo = 5. The sinks are rotated to positions 1..4, the window holds
  positions 5..2048, and position 4 is the first key that is dropped. At pos = 2049 the sinks move to 2..5 and
  position 5 is dropped as well.

### CDF

From the 49152 logits L of a row (`ints::cdf_counts`):
- M = max L. For each j: d = M - L_j (u64, below 2^32), t = (d * 94548) >> 20, e_j = voc_exp2[t & 4095] >> (t >> 12),
  and e_j = 0 if t >> 12 >= 31. sum = sum e_j (u64).
- count_j = floor(e_j * (2^24 - 49152) / sum) + 1 (u64; the product is below 2^54).
- The remainder 2^24 - sum count_j is added to the count of the first token (lowest id) with the largest count.
  This is not always the first argmax of the logits.
- A token's interval is [sum of the counts of lower ids, that + its count). Decoding looks for the token whose
  interval holds the target (`ints::cdf_query`).

`ints::cdf_counts` and `ints::cdf_query` are the definition. The engines compute the same integers in other ways: the
GPU on the device (`cdf.wgsl`, the division by an f32 estimate followed by an exact integer correction), the CPU
engine with `cdf_query_fast` (an f64 estimate followed by an exact integer fix-up). Both must equal the reference for
every input; `tn check cdf` and a unit test of tn-cpu compare them.

### What is not part of numerics-1

How rows are batched, the order of any sum, the ring buffer, the key chunking of attention, the GEMM tiling and the
number of precomputed RoPE rows. None of them changes a value above. The engines' tuning variables (`TN_ATT_CH`,
`TN_GEMV_MAX`, ...) select among such choices only.

### Pinned values

| what | value | checked by |
|---|---|---|
| SHA-256 of the V calibration file | `6990fdbca4d2871779e3f5d6d052874734fcdd697882481a65fca0e58fea98e5` | test `numerics_pins` (tn-runtime) |
| model fingerprint | `caf6625ec802c305` | `tn info`; test `numerics_pins` (needs the model) |
| RoPE rows of positions 0..2^24 | `f435ad1c3d948675` | `tn check rope` (CI gate) |
| RoPE rows of positions 0..4096 | `5ec73f2518c54700` | unit test of tn-model |
| forward, att8, W 2048, S 4, n 300 | `e078a6df71474d9f` | `scripts/check_all.sh` |
| forward, att8, W 64, S 4, n 300 (sink path) | `66bd2c3d79fd62db` | `scripts/check_all.sh` |
| forward, att8, W 700, S 4, n 1100 (sink path) | `fa5e687d1a90e3ab` | `scripts/check_all.sh` |

- **Model fingerprint**: XXH3-64 (seed 0) of the concatenation of, in this order:
  1. the embedding matrix: q of all rows as int8 bytes, then each row scale as m (u32 LE) and e (i32 LE);
  2. for each layer 0..29: gamma 1 (i32 LE); the qkv, o matrices (each as the embedding); gamma 2; the gate/up and down
     matrices; then the V scales as (m, e) pairs in [kv head][channel] order: s_v and inv_v for 8 bits, then s_v and
     inv_v for 16 bits (draft variant, Qmax 32767);
  3. the final gamma; INV127 and INV32767 as (m, e);
  4. att_exp2 and voc_exp2 (u32 LE), silu (i32 LE);
  5. the RoPE rows of positions 0..65535 (64 i32 LE each).

  It does not depend on how many RoPE rows an engine precomputes.
- **RoPE hash**: XXH3-64 (seed 0) of the rows of positions 0, 1, ..., n-1, each as 64 i32 little-endian
  (C_0, S_0, ..., C_31, S_31): 256 bytes per position.
- **Forward hashes**: `tn check forward alice29.txt --n N --window W --sinks 4` hashes the logits of the first N rows
  (token 0 at position 0, then the tokens of alice29.txt of the Canterbury corpus) as XXH3-64 of 8 zero bytes
  followed by the N * 49152 logits as i32 little-endian. Windows below 2048 are not numerics-1 files; they reach the sink path after
  a few hundred tokens.
- The golden files in `tests/golden/` decode and re-encode identically on every system in CI.

### Bounds

With W <= 2048 (refused above by both engines): the attention weight sum is at most 2048 * 2^16 = 2^27 (u32), and
the sum over keys of P * v is at most (2^16 + 1024) * 127 < 2^31 (it fits i32). |X| <= 2^27, so ss < 2^64. The
QK sum of 64 int8 products fits i32. Every linear accumulator is held exactly in i64.

## Draft only, no promise

`numerics-1-draft` is numerics-1 plus the options below. Files that use any of them are written as format version 0
with numerics `numerics-1-draft`. Nothing in this section is frozen: the values may change and such files may become
unreadable (FORMAT.md). Windows above 2048 keys are refused under both names.

### Other windows and sink counts

The engines compute any window 1 <= W <= 2048 with S < W, with the key set rule of numerics-1; with S = 0 the window
simply slides (lo = pos + 1 - W). Which values a file may carry is stated in FORMAT.md.

### att16: int16 attention

Everything as numerics-1 except:
- Q and K after RoPE are quantized to 16 bits (Qmax 32767, r = 16) with base 2^-16 and INV32767.
- Scores: the QK sum of 64 int16 products is held in i64; then apply64 as in numerics-1.
- V: v_c = clamp(apply(v_c, inv_v16[c], 0), -32767, 32767), with s_v16 = fx24(RN(a / 32767)) and
  inv_v16 = trunc32(RN(1 / (s_v16 * 2^16))).
- Probabilities with 15 bits: P = floor((e * 2^15 + floor(sum / 2)) / sum); output apply64(sum P * v_c, s_v16[c], 1).
- The KV cache holds int16 values, twice the size.
- Regression hashes (as in "Pinned values", `--att16`): W 2048, n 300: `4f52fe8e6b36da2b`; W 64, n 300:
  `0cdfa57e59cf9ba2`; W 700, n 1100: `121fb396e7c27ae3`. They pin the reference implementation, not a promise.

### Appendix A (draft): adaptive head, an optional integer stage after the logits

Added by the codec work on 2026-12-09. Status: draft, **off by default**. It is selected per file by the PREDICTOR key
`adaptive_head_shift` (docs/FORMAT.md). Reference implementation: `crates/tn-codec/src/head.rs`. Measured gain: see
the research notebook.

The adaptive head is Nacrith's "online bias" in integer form: a per-token bias on the logits, learned by gradient descent
on the coded distribution while the stream is coded. It runs on the host, after the model and before `cdf_counts`, so it
is the same code for every backend.

**State.** One vector `A[j]`, j = 0..V-1, of signed 64-bit integers per stream. `A` is all zero at the start of every
stream (so streams and blocks stay independent). Its unit is 2^-(24+k) nat, where k = `adaptive_head_shift`
(1 <= k <= 24). The learning rate is 2^-k; k = 10 is the closest power of two to Nacrith's 0.001.

**Per token**, with `L[j]` the model's Q.16 logits at this position and `t` the token to code:

1. Biased logits: `L'[j] = clamp(L[j] + rnd_shift(A[j], 8 + k), -2^31, 2^31 - 1)`.
   - `rnd_shift(v, s) = (v + 2^(s-1)) >> s` with an arithmetic shift (floor).
   - The sum is formed in 64 bits before the clamp.
2. Counts: `c = cdf_counts(L')` (section "CDF" of numerics-1). The token is coded with `c`.
3. Update: `A[j] = A[j] - c[j]` for every j, then `A[t] = A[t] + 2^24`.

Step 3 is `bias += lr * (onehot(t) - p)` with `p[j] = c[j] / 2^24`: the gradient of the coded cost `-ln p[t]` with
respect to the bias. With A in units of 2^-(24+k) nat the update is an exact integer and nothing is rounded when the
state is updated; the only rounding is the shift in step 1.

**Bounds.** The sum of `A` over j is always 0. `|A[j]| <= n * 2^24` after n tokens, so 64 bits hold for any stream the
format allows (n <= 2^24 gives |A| <= 2^48). The decoder performs the same three steps with the decoded token.

**Cost.** About 100,000 integer additions per token and 393 KB of state per stream. The counts must be computed on the
host from the full logit row, so the on-device CDF (`Backend::forward_cdf`) cannot be used, and on the encoder side the
rows of a stream are no longer independent (they are processed in order).

## History: the integer study (non-normative)

The rest of this document is the record of the integer study (2026-12-09) that chose the scheme. Its scripts, raw
results and lab record are kept in the project's research record, which is not part of this repository. It is not a
specification. Where it differs from numerics-1, numerics-1 holds. Known differences:
- The study's multiplier is a 24-bit mantissa with an i8 exponent. numerics-1 uses `Dy` (32-bit mantissa, i32
  exponent, truncating products); only the static scales are rounded to 24 bits (fx24).
- The study computes the RMSNorm token scale "by integer division". numerics-1 uses `recip` (Newton iterations) and
  Dy products.
- The study gives the CDF remainder to "the first argmax". numerics-1 gives it to the first token with the largest
  count.
- The study's RoPE table is round(cos(p * theta_j) * 2^14) for positions 0..2047, shipped as data. numerics-1 computes
  the rows for every position with the f64 sequence of "Tables", which differs from that formula in 649 entries at
  positions >= 1,890,373.
- The study's measurements use strided windows with restarted positions, not the engine's window with 4 sinks.

### Measured cost (alice29, LLM-only, the study's protocol)
The protocol differs from the engine's sliding window with 4 sinks:
- Each window is [BOS] + 2047 tokens, with stride 1024. Each window scores only its new tokens, and positions restart in every window.
- The figure is cdf-bpb: the cost under the coded CDF (total 2^24, min count 1).

| configuration | cdf-bpb | vs float |
|---|---|---|
| float reference (bf16 weights, fp64 math) | 0.92686 | baseline |
| W8 weights only (per output row) | 0.92730 | +0.05% |
| W8A8 matmuls only (rest float) | 0.93672 | +1.06% |
| W8A16 matmuls only (rest float) | 0.92730 | +0.05% |
| **full integer, recommended scheme (below)** | **0.92827** | **+0.15%** |
| full integer, but int16 Q/K/V in attention | 0.92748 | +0.07% (needs int64 QK accumulators) |
| full integer, but W8A8 matmuls | 0.93793 | +1.19% |
| full integer, but 8-bit attention probabilities | 1.05038 | +13.3% (do not use) |

Moving everything else to integers costs about 0.1% on top of W8A16. The cost comes almost entirely from the
int8 Q/K/V in attention. The other choices below are not sensitive: coarser fixed-point grids, smaller lookup
tables (LUTs) and 12-bit probabilities each changed the result by 0.05% or less.

### Notation
- `rnd_shift(v, s)` = `(v + (1 << (s-1))) >> s`: arithmetic shift, rounding half up (toward +inf).
- `div_rnd(a, b)` for b > 0 = `floor((2a + b) / (2b))`: floor division, so the rounding is correct for negative a too.
  In Rust use `div_euclid`. In WGSL write the floor explicitly, because i32 `/` truncates.
- `Qmax(b)` = 2^(b-1) - 1, so 127 for int8 and 32767 for int16. Quantization is symmetric and clamps to [-Qmax, Qmax].
- A **multiplier** is a static or dynamic real scale stored as (m: u32 with 24 significant bits, e: i8).
  Applying it is `rnd_shift(v * m, sh)` in int64.
- Scales that come from the model file are computed once by the converter and stored as integers, so engines never derive them.

### Tensors and formats
| item | format | scale |
|---|---|---|
| linear weights q/k/v/o/gate/up/down | int8 | static, one per output row: amax/127, stored as a multiplier |
| tied embedding / LM head | int8 per vocab row | static per row |
| RMSNorm gamma | int16, Q.12 | (max \|gamma\| < 8 holds for this model) |
| residual stream X | int32, Q.12 (R = 12) | observed max \|X\| = 8.0e7 (2^26.3); clamp to ±2^27 after every add |
| q, k, v, gate, up (linear outputs) | int32, Q.16 (F = 16) | observed max 4.8e6 |
| linear-layer inputs | int16 | dynamic per token: amax/32767 |
| Q, K for attention | int8 | dynamic per (token, head); the K scale is stored in the KV cache next to K |
| V for attention | int8 | static per (layer, kv-head, channel), calibrated, clamped |
| attention scores | int32, Q.12 (Z = 12) | |
| attention probabilities P | uint, 16 bits (sum ≈ 2^16) | 12 bits is equally good; 8 bits fails |
| logits | int32, Q.16 | observed max 2.9e6 |
| CDF | u32 counts, total 2^24 | min count 1 |

### Operations, in order
1. **Embedding.** `X = rnd_shift(E_q[t] * m_e[t], ...)` maps an int8 row onto the Q.12 residual grid.
2. **RMSNorm, folded into the next quantization.**
   - Compute `ss = Σ X_i²` as u64. Because |X| ≤ 2^27, this stays below 2^64; observed max 6.5e15.
   - Compute `rms = isqrt(ss / 576 + eps_int)`, where `eps_int = round(1e-5 · 2^(2R))` = 168 and isqrt is an exact integer floor square root.
   - Compute `Y_i = X_i · gamma_i` as int64; observed max 1.9e11.
   - Quantize per token: `amax = max|Y_i|`, `q_i = clamp(div_rnd(Y_i · 32767, amax))`.
   - The token scale is `s_t = amax / (32767 · 2^12 · rms)`, computed as a 24-bit multiplier by integer division.
     The rms only ever appears inside this per-token scale.
3. **Linear, W8A16.**
   - `acc = Σ q_x · q_w`. In theory this needs int64: the worst case is 127·32767·1536 = 6.4e9. The observed max is 2.6e8 (o_proj).
   - Portable rule: accumulate chunks of K ≤ 256 in i32, since 127·32767·256 < 2^31, then add the chunks in i64 (two u32 words in WGSL).
     The sum is exact, so the order of chunks does not matter.
   - Requantize the output to its target grid with `out = rnd(acc · s_t · s_w[c] · 2^frac)`, using the multiplier products.
     q/k/v/gate/up go to Q.16. o/down go straight to the residual grid Q.12, then `X += out` with the clamp.
4. **RoPE.**
   - Use an int16 table at Q.14: `C[p][j] = round(cos(p·θ_j)·2^14)` and likewise `S` for sin. It covers positions 0..2047 and 32 frequencies.
   - `Q'_i = rnd_shift(Q_i·C ∓ Q_{i±32}·S, 14)` on the Q.16 grid.
   - Ship the table as data (256 KB, or generate it with exact integer CORDIC) so engines never compute sin or cos at run time.
5. **Attention.**
   - Quantize Q and K dynamically per (token, head) to int8.
   - `acc = Σ_64 q·k` fits in i32 (max 1.6e5). `S = rnd(acc · s_q · s_k / 8 · 2^12)` gives Q.12.
   - Softmax over each row:
     - `D = max(S) - S`, with D ≥ 0.
     - `t = (D · 94548) >> (12 + 16 - 10)`, where 94548 = round(log2(e)·2^16), so t is in units of 2^-10.
     - `e = LUT_exp[t & 1023] >> (t >> 10)`, with `LUT_exp[i] = round(2^16 · 2^(-i/1024))` as u32. e = 0 if the shift is 17 or more. Masked keys get e = 0.
     - `sum = Σ e` as u32; it is at most 2048·2^16 = 2^27.
     - `P = (e·2^16 + sum/2) / sum` as u32/u64 integer division.
   - V is int8 with static per-channel scales (amax over calibration text / 127, clamped).
   - `acc = Σ P·v` is bounded by about 2^16·127 < 2^24; observed 8.3e6.
   - `O = rnd(acc · s_v[c] · 2^(16-16))` gives Q.16. O is then quantized per token to int16 as the o_proj input.
   - A 64-entry Q.12 exp LUT gave the same bpb (0.92813). Keep 1024 entries anyway, since the table is tiny.
6. **MLP.**
   - g and u are Q.16.
   - SiLU uses a LUT over [-16, 16] with step 1/64: 2049 int32 entries, Q.16 values `round(silu(i/64)·2^16)`.
     - Interpolate linearly between entries: `lo + rnd_shift((hi - lo)·frac, 10)`, where frac is the low 10 bits of g's Q.16 value.
     - For g ≥ 16 return g. For g ≤ -16 return 0.
   - `H = SiLU(g) · u` as int64 at Q.32; observed max 1.1e13.
   - Quantize H dynamically per token to int16 as the down_proj input. No requantization to an intermediate grid is needed.
   - Without interpolation, a step of 1/256 cost +0.01% and a step of 1/16 cost +0.06%.
7. **Final norm and LM head.**
   - Run step 2 on the final norm. The LM head output is logits L in Q.16.
8. **Softmax to CDF, exactly what gets coded.**
   - `D = max(L) - L`.
   - `t = (D · 94548) >> (16 + 16 - 12)`, in units of 2^-12.
   - `e = LUT_h[t & 4095] >> (t >> 12)`, with `LUT_h[i] = round(2^30 · 2^(-i/4096))`. e = 0 if the shift is 31 or more.
   - `sum = Σ e` as u64; it is at most 49152·2^30 < 2^46.
   - `count = floor(e · (2^24 - 49152) / sum) + 1`. The product is below 2^54 in u64.
   - Add `2^24 - Σ count` to the count of the first argmax.
   - The cost of the CDF itself (2^24 total, min 1) is +0.1% on the float model, and it is already included in every number above.
   - A 256-entry Q.24 head LUT gave the same bpb.

All LUTs and tables are tiny. **Ship them as constants or data in the model file** rather than computing them with
the platform libm, whose last-bit results differ between systems.

### Calibration
The static V scales, one per layer × kv-head × channel (30×3×64), come from the float model on 4094 tokens of enwik8
starting at offset 20,000,000. They are max|v| with no margin; values beyond it are clamped. Everything else is
either dynamic per token or a static scale of the weights.

### Alternatives if speed matters more than about 0.1–0.2%
- **W8A8 with activations scaled per token per 64-element group: +0.23% for the matmuls alone.**
  - It allows packed int8 dot products (`dot4I8Packed`), with one i32 accumulator and one scale multiply per 64-element group.
  - The full-integer version of this was not measured.
- **Plain per-token W8A8: +1.1–1.2%.** Not recommended.
- **int16 attention (Q, K, V with 15-bit P): saves about 0.09%,** but it needs int64 QK accumulators (observed 1.0e10) and a KV cache twice the size.

### What was not measured
- **The engine's own window protocol.** The study used strided windows with BOS at position 0 and restarted positions,
  not the ring-buffer sliding window with 4 rotated sinks. Deltas between variants are protocol-matched, and the
  prototype's W8A16 + 4-sink result (0.9243 vs 0.923 float) agrees.
  Sink keys re-rotated at query time need the same integer RoPE, applied to the cached int8 K. That is not simulated.
  The cached K is int8 quantized per token after RoPE, so re-rotating a sink needs a fixed rule: rotate the int8 K
  with the table, then re-quantize it. Alternatively, keep the 4 sink keys before RoPE on the Q.16 grid.
- **Exact bit-level conformance.**
  - Requantization was emulated as fp64 products with 24-bit multipliers, then explicit rounding. It is faithful,
    but it does not define the exact int64 operation order; the Rust reference implementation must fix that order.
  - Tie cases can differ from the simulation by 1 ulp, which has no measurable bpb impact.
- **Other text.** Only alice29 was tested; no other text or language was checked.
- **Other models.** Only the 135M teacher was tested, not draft or ensemble models.
- **SmoothQuant and outlier channels.** Not tried, because W8A16 made them unnecessary.
- **Speed.** Nothing was timed.
