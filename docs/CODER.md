# The `.tnc` entropy coder: `rc56` (coder id 1)

> **Status: frozen with format version 1 (2026-12-10).** The coder is part of how bits are interpreted, so any
> change gets a new coder id. Draft files (format version 0) use the same coder.

This document is normative. The reference implementation is `crates/tn-codec/src/rc.rs`. Its tests include an
independent big-number encoder that must produce the same bytes.

`rc56` is a byte-oriented range coder with a 56-bit window, exact carry propagation and a fixed frequency total of
2^24. It uses only unsigned 64-bit integer additions, subtractions, multiplications, shifts and one division. No
intermediate value exceeds 2^57, so no operation can overflow and every language produces the same bytes.
There is no floating point.

## 1. What is coded

A stream is a sequence of symbols. Symbol number `i` is coded against a table of counts `c_i[0..V)`:
- every count is at least 1,
- the counts sum to exactly `T = 2^24`.

For a token stream the table is the output of `cdf_counts` (docs/NUMERICS.md, step 8) for the model's prediction at that
position, and `V` = 49152. The symbol `s` owns the interval `[cum, cum + freq)` with
`cum = c[0] + ... + c[s-1]` and `freq = c[s]`. Symbols are ordered by token id.

The number of symbols is not stored in the stream. It comes from the block metadata (docs/FORMAT.md).

## 2. Constants

```
T    = 2^24       frequency total
TOP  = 2^56       window size
BOT  = 2^48       renormalization threshold
```

## 3. Encoder

State:

| name | type | initial value | meaning |
|---|---|---|---|
| `low` | u64 | 0 | lower end of the interval inside the window; bit 56 is a carry that has not been propagated yet |
| `range` | u64 | `TOP` | width of the interval |
| `cache` | u8 | 0 | the last byte shifted out of the window, held back because a carry may still change it |
| `pending` | u64 | 0 | number of `0xFF` bytes that follow `cache` and are held back for the same reason |
| `started` | bool | false | false until the first byte has been produced |

Invariants between symbols: `BOT <= range <= TOP` and `low + range <= 2^57`.

### 3.1 `emit(b)`

```
if started: append byte b to the output
else:       started = true          # the first byte is always 0 and is not stored
```

The first byte produced is the initial `cache`. The interval never leaves `[0, TOP)` of the initial window, so no carry
can reach it and it is always 0.

### 3.2 `shift_low()`

```
if low < 0xFF * 2^48  or  low >= TOP:
    carry = low >> 56                      # 0 or 1
    emit((cache + carry) mod 256)
    repeat pending times: emit((0xFF + carry) mod 256)
    pending = 0
    cache = (low >> 48) mod 256
else:
    pending = pending + 1                  # top byte is 0xFF and no carry is known yet
low = (low mod 2^48) * 256
```

### 3.3 `encode(cum, freq)`

```
r     = range >> 24
low   = low + r * cum
range = r * freq
while range < BOT:
    shift_low()
    range = range * 256
```

`r >= 2^24`, so the relative loss from truncating `range / T` is below 2^-24 per symbol.

### 3.4 `finish()`

The encoder chooses the value inside `[low, low + range)` that has the most trailing zero bytes, writes the bytes of
that value that are not trailing zeros, and stops. The decoder reads zero bytes past the end of the stream.

```
v = low rounded up to a multiple of 2^56          # 0 if low = 0, else 2^56
k = 0
if v - low >= range:
    v = low rounded up to a multiple of 2^48      # always inside the interval, since range >= 2^48
    k = 1
low = v
repeat k + 1 times: shift_low()
remove every trailing 0x00 byte from the output
```

("Rounded up to a multiple of `m`" is `(low + m - 1) & ~(m - 1)`.)

A stream may be empty: for example a stream with no symbols, or a stream whose interval contains 0.

## 4. Decoder

State: `code` (u64), `range` (u64, initially `TOP`), and a read position in the stream bytes.

`next_byte()` returns the next byte of the stream, or 0 once the stream is exhausted.

Initialization:

```
code = 0
repeat 7 times: code = code * 256 + next_byte()
```

To decode one symbol with counts `c`:

```
r      = range >> 24
target = min(code / r, T - 1)              # integer division
s      = the symbol with cum <= target < cum + c[s], where cum = c[0] + ... + c[s-1]
code   = code - r * cum
range  = r * c[s]
while range < BOT:
    code  = (code mod 2^56) * 256 + next_byte()
    range = range * 256
```

For a stream written by the encoder above, `code < range` always holds, the `min` never applies, and `code` stays below
2^56. A decoder must not rely on that for corrupt input: the `min` and the `mod 2^56` keep every value in range.
(The reference implementation gets the `mod` from u64 wrap-around on the shift; the result is the same for valid
streams, and corrupt streams are rejected by checksums, not by the coder.)

`target` depends only on the coder state, not on the counts. A backend can therefore be asked for "the symbol whose
interval contains `target`" and compute the answer where the distribution lives (`Backend::forward_cdf`).

After the last symbol of a stream the decoder has read every byte the encoder wrote, with at least 6 positions to
spare. Proof: let `s` be the number of renormalization steps (iterations of the `while` loop) over all symbols of the
stream. `range` evolves the same way in the encoder and the decoder, so `s` is the same in both. The decoder reads
`7 + s` positions (7 at initialization, one per step). The encoder calls `shift_low()` `s` times while coding and
`k + 1` times in `finish()` (`k` is 0 or 1). The bytes it can emit are the initial `cache` (0, not stored) and one
byte per call, except that the byte of the last call stays in `cache` and is never emitted. So it stores at most
`s + k <= s + 1` bytes, before trailing zeros are removed, and `s + 1 <= 7 + s - 6`.

So in a valid stream no byte is left unread. **Format version 1: a reader refuses a stream whose length exceeds the
positions its decoder has read** (FORMAT.md section 3). Draft files are not checked. This does not make a stream
canonical: other bytes that the decoder does read may decode to other symbols, which the block checksum catches.
The reference tests check the bound on random streams (`rc.rs`, `roundtrip`: read position >= length + 6).

## 5. Test vectors

Counts are given as lists; symbols are indices into them.

| counts | symbols | stream bytes (hex) |
|---|---|---|
| any | (none) | (empty) |
| `[2^23, 2^23]` | 0 | (empty) |
| `[2^23, 2^23]` | 1 | `80` |
| `[1, 2^24 - 1]` | 0 | (empty) |
| `[1, 2^24 - 1]` | 1, 0 | `00 00 01` |
| `[2^22, 2^22, 2^22, 2^22]` | 3, 0, 1, 2, 3, 3, 0, 1 | `C6 F1` |

`cargo test -p tn-codec rc::` runs these, round trips over random tables (2 to 49152 symbols, flat to extremely
skewed), carry-chain stress cases, and compares every stream with the big-number reference encoder.

## 6. Why this coder

- **Precision.** With a total of 2^24, a 32-bit range coder keeps as few as 8 bits of `range / T`, which wastes up to
  a bit per symbol in the worst case. The 56-bit window keeps at least 24 bits. Measured overhead on random tests:
  below 0.001% plus about one byte per stream for the flush.
- **Exact carry.** Carry-less coders shrink the range when it straddles a byte boundary, which costs bits at
  unpredictable places. Here carries are propagated exactly through `cache` and `pending`.
- **Short streams.** The flush writes one byte or none, and trailing zero bytes are not stored. A block with 32 streams
  spends about 32 bytes on termination instead of about 224.
- **Portable.** Everything fits in u64 without overflow, so C, Rust, WGSL (as two u32), JavaScript BigInt and Python
  give the same bytes.
