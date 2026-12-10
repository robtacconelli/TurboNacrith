//! `rc56`: the range coder of the `.tnc` format (coder id 1). Normative text: docs/CODER.md.
//!
//! A byte-oriented range coder with a 56-bit window in a u64, exact carry propagation
//! (cache byte + count of pending 0xFF bytes, as in LZMA's `rc_shift_low`, widened from
//! 32 to 56 bits) and frequencies with a fixed total of 2^24. Only u64 additions,
//! multiplications, shifts and one division (decoder) are used, and no operation can
//! overflow, so any language reproduces it bit for bit.
//!
//! State invariants (encoder): `2^48 <= range <= 2^56` between symbols and
//! `low + range <= 2^57`; bit 56 of `low` is a carry that has not been propagated yet.

/// log2 of the frequency total every symbol is coded against.
pub const TOTAL_BITS: u32 = 24;
pub const TOTAL: u32 = 1 << TOTAL_BITS;
const TOP: u64 = 1 << 56;
const BOT: u64 = 1 << 48;

pub struct Encoder {
    low: u64,
    range: u64,
    cache: u8,
    pending: u64,
    started: bool,
    out: Vec<u8>,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Encoder {
        Encoder { low: 0, range: TOP, cache: 0, pending: 0, started: false, out: Vec::new() }
    }

    #[inline]
    fn emit(&mut self, b: u8) {
        if self.started {
            self.out.push(b);
        } else {
            // The first byte is the initial cache: always 0 (the interval never leaves [0, 2^56)),
            // so it is not stored.
            debug_assert_eq!(b, 0);
            self.started = true;
        }
    }

    fn shift_low(&mut self) {
        if self.low < (0xFFu64 << 48) || self.low >= TOP {
            let carry = (self.low >> 56) as u8;
            self.emit(self.cache.wrapping_add(carry));
            for _ in 0..self.pending {
                self.emit(0xFFu8.wrapping_add(carry));
            }
            self.pending = 0;
            self.cache = (self.low >> 48) as u8;
        } else {
            self.pending += 1;
        }
        self.low = (self.low & (BOT - 1)) << 8;
    }

    /// Code a symbol that owns `[cum, cum + freq)` of the total 2^24 (`freq >= 1`).
    #[inline]
    pub fn encode(&mut self, cum: u32, freq: u32) {
        debug_assert!(freq >= 1 && cum as u64 + freq as u64 <= TOTAL as u64);
        let r = self.range >> TOTAL_BITS;
        self.low += r * cum as u64;
        self.range = r * freq as u64;
        while self.range < BOT {
            self.shift_low();
            self.range <<= 8;
        }
    }

    /// Code symbol `sym` of a table of counts that sums to 2^24.
    pub fn encode_symbol(&mut self, counts: &[u32], sym: usize) {
        let cum: u64 = counts[..sym].iter().map(|&c| c as u64).sum();
        self.encode(cum as u32, counts[sym]);
    }

    /// Bytes produced so far (a lower bound of the final length minus one or two bytes).
    pub fn len(&self) -> usize {
        self.out.len()
    }

    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }

    /// Terminate: pick the value in `[low, low + range)` with the most trailing zero bytes,
    /// write its non-zero prefix. The decoder reads zeros past the end of the stream.
    pub fn finish(mut self) -> Vec<u8> {
        // k = 0: a multiple of 2^56 (0, or 2^56 = pure carry); k = 1: a multiple of 2^48,
        // which always exists because range >= 2^48.
        let mut k = 0u32;
        let v = loop {
            let m = (1u64 << (56 - 8 * k)) - 1;
            let v = (self.low + m) & !m;
            if v - self.low < self.range {
                break v;
            }
            k += 1;
        };
        self.low = v;
        for _ in 0..=k {
            self.shift_low();
        }
        debug_assert_eq!(self.pending, 0);
        while self.out.last() == Some(&0) {
            self.out.pop();
        }
        self.out
    }
}

pub struct Decoder<'a> {
    code: u64,
    range: u64,
    data: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Decoder<'a> {
        let mut d = Decoder { code: 0, range: TOP, data, pos: 0 };
        for _ in 0..7 {
            d.code = (d.code << 8) | d.next_byte();
        }
        d
    }

    #[inline]
    fn next_byte(&mut self) -> u64 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        b as u64
    }

    /// The cumulative-frequency value of the next symbol, in `0..2^24`.
    #[inline]
    pub fn target(&self) -> u32 {
        let r = self.range >> TOTAL_BITS;
        (self.code / r).min(TOTAL as u64 - 1) as u32
    }

    /// Remove the symbol that owns `[cum, cum + freq)`; `cum <= target() < cum + freq`.
    #[inline]
    pub fn consume(&mut self, cum: u32, freq: u32) {
        let r = self.range >> TOTAL_BITS;
        // r * cum <= code because cum <= target <= code / r
        self.code -= r * cum as u64;
        self.range = r * freq as u64;
        while self.range < BOT {
            // the mask only matters for corrupt input (valid streams keep code < range)
            self.code = ((self.code & (TOP - 1)) << 8) | self.next_byte();
            self.range <<= 8;
        }
    }

    /// Decode one symbol from a table of counts that sums to 2^24.
    pub fn decode_symbol(&mut self, counts: &[u32]) -> usize {
        let t = self.target();
        let mut cum = 0u32;
        let mut sym = counts.len() - 1;
        for (i, &c) in counts.iter().enumerate() {
            if t - cum < c {
                sym = i;
                break;
            }
            cum += c;
        }
        // cum <= target holds on every path (the scan stops before cum would pass target), so
        // consume() cannot underflow even if the table does not sum to 2^24
        self.consume(cum, counts[sym]);
        sym
    }

    /// True if every byte of the stream has been read. Always the case after the last symbol
    /// of a stream written by `Encoder::finish`: the decoder has then read 7 + s byte
    /// positions (s = renormalization shifts, the same in encoder and decoder) and the
    /// encoder wrote at most s + 1 bytes. A reader of format version 1 refuses a stream for
    /// which this is false.
    pub fn exhausted(&self) -> bool {
        self.pos >= self.data.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            // splitmix64
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
        pub fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Random counts with total 2^24 and min 1; `skew` picks how peaked the table is.
    pub fn random_counts(rng: &mut Rng, n: usize, skew: u32) -> Vec<u32> {
        let mut w: Vec<u64> = (0..n)
            .map(|_| {
                let x = rng.below(1 << 20) + 1;
                match skew {
                    0 => x,
                    1 => x * x,
                    _ => {
                        if rng.below(8) == 0 {
                            x << 20
                        } else {
                            1
                        }
                    }
                }
            })
            .collect();
        if skew == 3 {
            // one symbol owns almost everything
            let j = rng.below(n as u64) as usize;
            w.iter_mut().for_each(|x| *x = 0);
            w[j] = 1;
        }
        let sum: u64 = w.iter().sum::<u64>().max(1);
        let free = TOTAL as u64 - n as u64;
        let mut c: Vec<u32> = w.iter().map(|&x| ((x as u128 * free as u128 / sum as u128) as u32) + 1).collect();
        let tot: u64 = c.iter().map(|&x| x as u64).sum();
        let best = (0..n).max_by_key(|&i| c[i]).unwrap();
        c[best] += (TOTAL as u64 - tot) as u32;
        assert_eq!(c.iter().map(|&x| x as u64).sum::<u64>(), TOTAL as u64);
        c
    }

    fn sample(rng: &mut Rng, counts: &[u32]) -> usize {
        let t = rng.below(TOTAL as u64) as u32;
        let mut cum = 0;
        for (i, &c) in counts.iter().enumerate() {
            if t - cum < c {
                return i;
            }
            cum += c;
        }
        unreachable!()
    }

    /// Independent reference: the same interval arithmetic, but `low` is an explicit
    /// big-endian byte string with naive carry propagation (no cache / pending trick).
    struct RefEncoder {
        digits: Vec<u8>, // bytes already shifted out of the window, most significant first
        low: u64,        // window, < 2^56
        range: u64,
    }
    impl RefEncoder {
        fn new() -> Self {
            RefEncoder { digits: Vec::new(), low: 0, range: TOP }
        }
        fn add(&mut self, x: u64) {
            self.low += x;
            if self.low >= TOP {
                self.low -= TOP;
                let mut i = self.digits.len();
                loop {
                    assert!(i > 0, "carry out of the number");
                    i -= 1;
                    if self.digits[i] == 0xFF {
                        self.digits[i] = 0;
                    } else {
                        self.digits[i] += 1;
                        break;
                    }
                }
            }
        }
        fn encode(&mut self, cum: u32, freq: u32) {
            let r = self.range >> TOTAL_BITS;
            self.add(r * cum as u64);
            self.range = r * freq as u64;
            while self.range < BOT {
                self.digits.push((self.low >> 48) as u8);
                self.low = (self.low & (BOT - 1)) << 8;
                self.range <<= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            // leading (dropped) byte, to give a possible final carry somewhere to go
            self.digits.insert(0, 0);
            let m0 = TOP - 1;
            let v0 = (self.low + m0) & !m0;
            if v0 - self.low < self.range {
                let d = v0 - self.low;
                self.add(d);
            } else {
                let m1 = BOT - 1;
                let v1 = (self.low + m1) & !m1;
                let d = v1 - self.low;
                self.add(d);
                self.digits.push((self.low >> 48) as u8);
            }
            assert_eq!(self.digits.remove(0), 0);
            while self.digits.last() == Some(&0) {
                self.digits.pop();
            }
            self.digits
        }
    }

    fn roundtrip(tables: &[Vec<u32>], syms: &[(usize, usize)]) -> Vec<u8> {
        let mut e = Encoder::new();
        let mut re = RefEncoder::new();
        for &(t, s) in syms {
            let cum: u64 = tables[t][..s].iter().map(|&c| c as u64).sum();
            e.encode_symbol(&tables[t], s);
            re.encode(cum as u32, tables[t][s]);
        }
        let bytes = e.finish();
        assert_eq!(bytes, re.finish(), "fast encoder differs from the big-number reference");
        let mut d = Decoder::new(&bytes);
        for (i, &(t, s)) in syms.iter().enumerate() {
            assert_eq!(d.decode_symbol(&tables[t]), s, "symbol {i}");
        }
        // the decoder has read 7 + (shifts) positions, the encoder wrote at most shifts + 1
        // bytes: every byte is read, with at least 6 positions to spare (CODER.md section 4)
        assert!(d.exhausted());
        assert!(d.pos >= bytes.len() + 6, "read {} positions of {} bytes", d.pos, bytes.len());
        bytes
    }

    #[test]
    fn empty_and_tiny() {
        assert!(Encoder::new().finish().is_empty());
        let t = vec![vec![TOTAL / 2, TOTAL / 2]];
        assert!(roundtrip(&t, &[(0, 0)]).is_empty()); // value 0 lies in the first half
        assert_eq!(roundtrip(&t, &[(0, 1)]), vec![0x80]);
        let t = vec![vec![1, TOTAL - 1]];
        // the 2^-24 symbol costs 3 bytes
        assert_eq!(roundtrip(&t, &[(0, 0)]).len(), 0);
        assert_eq!(roundtrip(&t, &[(0, 1), (0, 0)]), vec![0, 0, 1]);
    }

    #[test]
    fn known_vector() {
        // 4 symbols with counts 2^22 each: the coder degenerates to writing 2 bits per symbol.
        let t = vec![vec![TOTAL / 4; 4]];
        let syms: Vec<(usize, usize)> = [3, 0, 1, 2, 3, 3, 0, 1].iter().map(|&s| (0, s)).collect();
        assert_eq!(roundtrip(&t, &syms), vec![0b11000110, 0b11110001]);
    }

    #[test]
    fn carry_chains() {
        // Always the top symbol: low creeps towards all-ones (long 0xFF runs), then a low
        // symbol far down the stream. Also the mirrored case.
        let t = vec![vec![1, TOTAL - 1], vec![TOTAL - 1, 1], vec![TOTAL / 2, TOTAL / 2], vec![3, TOTAL - 6, 3]];
        let mut rng = Rng(7);
        for round in 0..200 {
            let mut syms = Vec::new();
            let n = 1 + rng.below(400) as usize;
            for _ in 0..n {
                let tb = match round % 4 {
                    0 => 1,
                    1 => 3,
                    _ => rng.below(4) as usize,
                };
                let s = match round % 4 {
                    0 => 1, // 0xFFFFFF.. then carry candidates
                    1 => 2,
                    _ => rng.below(t[tb].len() as u64) as usize,
                };
                syms.push((tb, s));
            }
            // tail that can trigger the carry
            for _ in 0..rng.below(4) {
                let tb = rng.below(4) as usize;
                syms.push((tb, rng.below(t[tb].len() as u64) as usize));
            }
            roundtrip(&t, &syms);
        }
    }

    #[test]
    fn fuzz_roundtrip() {
        let mut rng = Rng(0x1234_5678);
        let mut total_bits = 0f64;
        let mut total_bytes = 0usize;
        for it in 0..400 {
            let ntab = 1 + rng.below(6) as usize;
            let tables: Vec<Vec<u32>> = (0..ntab)
                .map(|_| {
                    let n = match rng.below(5) {
                        0 => 2,
                        1 => 3 + rng.below(10) as usize,
                        2 => 256,
                        3 => 1000 + rng.below(3000) as usize,
                        _ => 2 + rng.below(64) as usize,
                    };
                    let skew = rng.below(4) as u32;
                    random_counts(&mut rng, n, skew)
                })
                .collect();
            let n = if it % 50 == 0 { 20000 } else { rng.below(600) as usize };
            let uniform_pick = rng.below(4) == 0; // also code improbable symbols often
            let syms: Vec<(usize, usize)> = (0..n)
                .map(|_| {
                    let t = rng.below(ntab as u64) as usize;
                    let s = if uniform_pick { rng.below(tables[t].len() as u64) as usize } else { sample(&mut rng, &tables[t]) };
                    (t, s)
                })
                .collect();
            let bytes = roundtrip(&tables, &syms);
            let bits: f64 = syms.iter().map(|&(t, s)| 24.0 - (tables[t][s] as f64).log2()).sum();
            // at most 2 bytes over the information content (flush), and no measurable loss
            // from the 2^-32 range truncation on long streams
            assert!((bytes.len() as f64) * 8.0 <= bits * 1.00001 + 16.0, "{} bytes for {bits} bits", bytes.len());
            total_bits += bits;
            total_bytes += bytes.len();
        }
        // on average the flush costs about a byte per stream
        assert!(total_bytes as f64 * 8.0 <= total_bits + 400.0 * 10.0, "{total_bytes} bytes for {total_bits} bits");
    }

    #[test]
    fn vocab_sized_tables() {
        let mut rng = Rng(99);
        let tables: Vec<Vec<u32>> = (0..3).map(|i| random_counts(&mut rng, 49152, i)).collect();
        let syms: Vec<(usize, usize)> = (0..3000)
            .map(|_| {
                let t = rng.below(3) as usize;
                (t, sample(&mut rng, &tables[t]))
            })
            .collect();
        roundtrip(&tables, &syms);
    }

    #[test]
    fn garbage_does_not_panic() {
        let mut rng = Rng(5);
        let t = random_counts(&mut rng, 300, 1);
        for len in [0usize, 1, 3, 7, 8, 100] {
            let data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            let mut d = Decoder::new(&data);
            for _ in 0..500 {
                assert!(d.decode_symbol(&t) < 300);
            }
        }
        let mut d = Decoder::new(&[0xFF; 64]);
        for _ in 0..500 {
            d.decode_symbol(&t);
        }
    }
}
