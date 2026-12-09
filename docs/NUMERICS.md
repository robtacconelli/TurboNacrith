# TurboNacrith numerics: integer-only forward pass (SmolLM2-135M)

Status: recommendation from the integer study (2026-12-09). The scripts are in `study/` (`sim.py`, `run.py`),
the raw results are in `study/results.jsonl`, and the lab record is in turbonacrith-research/NOTEBOOK.md.

## Why integers
Integer addition is associative. If every value that can influence the coded probabilities is an integer, and
every rounding step is defined below, then any reduction order, tiling, GPU vendor, driver or CPU produces the
same bits. No floating point is used anywhere in the forward pass, the softmax or the CDF.

## Measured cost (alice29, LLM-only, the study's protocol)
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

## Notation
- `rnd_shift(v, s)` = `(v + (1 << (s-1))) >> s`: arithmetic shift, rounding half up (toward +inf).
- `div_rnd(a, b)` for b > 0 = `floor((2a + b) / (2b))`: floor division, so the rounding is correct for negative a too.
  In Rust use `div_euclid`. In WGSL write the floor explicitly, because i32 `/` truncates.
- `Qmax(b)` = 2^(b-1) - 1, so 127 for int8 and 32767 for int16. Quantization is symmetric and clamps to [-Qmax, Qmax].
- A **multiplier** is a static or dynamic real scale stored as (m: u32 with 24 significant bits, e: i8).
  Applying it is `rnd_shift(v * m, sh)` in int64.
- Scales that come from the model file are computed once by the converter and stored as integers, so engines never derive them.

## Tensors and formats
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

## Operations, in order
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

## Calibration
The static V scales, one per layer × kv-head × channel (30×3×64), come from the float model on 4094 tokens of enwik8
starting at offset 20,000,000. They are max|v| with no margin; values beyond it are clamped. Everything else is
either dynamic per token or a static scale of the weights.

## Alternatives if speed matters more than about 0.1–0.2%
- **W8A8 with activations scaled per token per 64-element group: +0.23% for the matmuls alone.**
  - It allows packed int8 dot products (`dot4I8Packed`), with one i32 accumulator and one scale multiply per 64-element group.
  - The full-integer version of this was not measured.
- **Plain per-token W8A8: +1.1–1.2%.** Not recommended.
- **int16 attention (Q, K, V with 15-bit P): saves about 0.09%,** but it needs int64 QK accumulators (observed 1.0e10) and a KV cache twice the size.

## What was not measured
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

## Pinned operation order (numerics-1 draft, normative Rust reference)

Added by the Rust prototype on 2026-12-09. The normative definition is `crates/tn-model/src/ints.rs` plus the
forward pass in `crates/tn-cpu/src/lib.rs`. The WGSL kernels mirror them line by line and are tested bit for
bit (`tn check prims|matmul|forward`). Where the study left a choice, the following is fixed. Version string:
`numerics-1-draft`. It is not frozen.

**Multipliers.** Every scale is a `Dy` = (m: u32, e: i32), value m·2^e, with m ∈ [2^31, 2^32) or m = 0.
- Static scales are rounded to 24 significant bits at load time with `fx24`, half up on the exact f64 value,
  then stored as m<<8. That covers weight rows amax/127, V channels amax/qmax, and the embedding/head rows.
- Runtime scales use truncating `Dy::mul`, plus `Dy::recip` (6 Newton steps in Q29), in the order given below.
- `apply(acc, d, f)` = rnd(acc·d·2^f): one u32×u32 → u64 product, then a shift that rounds the *signed* value
  half up (half up on |v| for v ≥ 0, half down on |v| for v < 0). The result saturates to ±(2^31−1).
- `apply64` on an i64 accumulator with |acc| ≥ 2^31 first rounds acc to 31 bits by a shift `sh`, using the same
  signed rule, and adds `sh` to the exponent. This double rounding is part of the definition.

**Dynamic quantization of a row** to b bits (b = 16 for linear inputs, 8 or 16 for attention Q/K):
- amax = max|v| (u64). k = max(0, bitlen(amax) − r), with r = 16 for 16-bit and r = 24 for 8-bit.
- am = rsr(amax, k), where rsr is half up on the magnitude.
- q = sign·floor((2·Qmax·rsr(|v|, k) + am − [v<0]) / (2·am)). This is rnd(v·Qmax/amax), rounded half up, computed
  after both v and amax are reduced to r bits. It fits u32 for both bit widths.
- The row scale is ((base · Dy(am)) · 2^k) · Dy(1/Qmax), as Dy operations in that order.

**Per-step order.**
1. Embedding: `X = clamp(apply(E_q, s_e, 12), ±2^27)`.
2. RMSNorm:
   - ss = Σ X² (u64); rms = isqrt(ss / 576 + 168) (exact floor sqrt).
   - Y = X·γ (i64), quantized as above with base `recip(Dy(rms))·2^-12`.
3. Linear: exact i64 accumulation, then `apply64(acc, s_t·s_w, frac)`, with s_t·s_w a truncating Dy product.
   - q/k/v/gate/up use frac = 16.
   - o/down use frac = 12, then `X = clamp(X + out, ±2^27)`.
4. RoPE: Q.14 table. `rnd_shift(a·C − b·S, 14)` and `rnd_shift(b·C + a·S, 14)`, computed in i64, saturated to i32,
   on the 64-wide head vector with pairs (i, i+32).
   - Q and K are then quantized per (token, head) with base 2^-16.
   - The table is built by deterministic f64 code (no libm) for positions 0..max_pos. The engine uses absolute
     positions, so the table must cover the whole file. That is 256 B per position; see open points.
5. Attention:
   - Score `S = apply64(Σ q·k, s_q·s_k, 12 − 3)`.
   - Weight: d = max(S) − S (u32). e = 0 if d ≥ 2^24. Otherwise t = (d·94548) >> 18 (u64 product), and
     e = LUT[t & 1023] >> (t >> 10), with e = 0 if the shift is 17 or more.
   - Probability: sum = Σ e (u32); P = floor((e·2^pb + floor(sum/2)) / sum), using a u64 numerator.
   - V: `v_q = clamp(apply(v, inv_v[c], 0), ±Qmax)`, with inv_v = Dy(2^-16 / s_v) at load time.
   - Output: `O = apply64(Σ P·v_q, s_v[c], 16 − pb)`.
   - O is then quantized to int16 per token, with base 2^-16.
6. MLP:
   - SiLU LUT interpolation: `lo + ((hi − lo)·frac + 512) >> 10`.
   - H = SiLU(g)·u (i64), quantized to int16 per token with base 2^-32.
7. Final norm as step 2, then the head with `apply64(acc, s_t·s_e, 16)`, giving logits in Q.16 (natural-log units).
8. CDF, exactly as specified above:
   - d = max − L (i64); t = (d·94548) >> 20; e = LUT_h[t & 4095] >> (t >> 12), or 0 if the shift is 31 or more.
   - count = floor(e·(2^24 − 49152) / Σe) + 1.
   - The remainder goes to the first maximal count.
   - Engines compute this on the host from the integer logits (`ints::cdf_counts`), so it is shared code.

**Attention variants.** Both are implemented and bit-exact across backends:
- `att8` (recommended above): int8 Q/K/V, pb = 16, i32 QK accumulation.
- `att16`: int16 Q/K/V, pb = 15, i64 QK accumulation, and a KV cache twice the size.

**Sinks** (engine window rule: W = 2048 keys, the first S = 4 positions kept once pos ≥ W):
- Rule A, the default: the sink K is stored before RoPE on the Q.16 grid (i32). At query time it is rotated to
  its effective position lo − S + i and quantized exactly like a fresh key.
- Rule B, measured on CPU only: rotate the stored quantized K by (lo − S) and re-quantize.
- The choice was made from measured bpb; see the research notebook.

## Appendix A (draft): adaptive head, an optional integer stage after the logits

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
   - `rnd_shift(v, s) = (v + 2^(s-1)) >> s` with an arithmetic shift (floor), as elsewhere in this document.
   - The sum is formed in 64 bits before the clamp.
2. Counts: `c = cdf_counts(L')` (step 8 above). The token is coded with `c`.
3. Update: `A[j] = A[j] - c[j]` for every j, then `A[t] = A[t] + 2^24`.

Step 3 is `bias += lr * (onehot(t) - p)` with `p[j] = c[j] / 2^24`: the gradient of the coded cost `-ln p[t]` with
respect to the bias. With A in units of 2^-(24+k) nat the update is an exact integer and nothing is rounded when the
state is updated; the only rounding is the shift in step 1.

**Bounds.** The sum of `A` over j is always 0. `|A[j]| <= n * 2^24` after n tokens, so 64 bits hold for any stream the
format allows (n <= 2^24 gives |A| <= 2^48). The decoder performs the same three steps with the decoded token.

**Cost.** About 100,000 integer additions per token and 393 KB of state per stream. The counts must be computed on the
host from the full logit row, so the on-device CDF (`Backend::forward_cdf`) cannot be used, and on the encoder side the
rows of a stream are no longer independent (they are processed in order).
