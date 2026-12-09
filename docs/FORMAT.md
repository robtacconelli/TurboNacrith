# `.tnc` container format: draft v0 (revision 2)

> **Status: DRAFT. Not frozen.** Anything here may change until the user approves format version 1.
> Files written in draft versions (format version 0) carry no compatibility promise.

This is the file format of the portable Rust/wgpu TurboNacrith. It is a new format. It is unrelated to Nacrith's NC05/NC06
and to the unpublished Python TurboNacrith prototype, and the Rust tool does not read those files.
File extension: **`.tnc`**.

The implementation is `crates/tn-codec` (`container.rs` for the structures, `pipeline.rs` for reading and writing).
The entropy coder is specified in [CODER.md](CODER.md), the model arithmetic in [NUMERICS.md](NUMERICS.md).
Section 8 lists what changed since the first draft.

## 1. Layout

```
file   := magic header block* end
magic  := "TNC1"                                   4 bytes; names the format family and never changes
header := u32le len  section*  u64le xxh3_64(sections)
block  := "TB" varint meta_len  meta  u64le xxh3_64(meta)  payload
end    := "TE" u32le len  section*  u64le xxh3_64(sections)  u32le back  "1CNT"
```

- `len` is the byte length of the section list that follows it.
- `back` is the distance in bytes from the `T` of `"TE"` to the `back` field itself (`len + 14`). A reader of a seekable
  file finds the end record from the last 8 bytes without walking the blocks.
- A file that does not end with a valid end record is incomplete. Nothing may follow the end record.
- The format version number is not part of the magic. It is the first (critical) section of the header, so a reader can
  always tell which version wrote a file and refuse it cleanly if it does not support that version.
- An empty input gives a file with a header, no block, and an end record.

The header holds only what is known before the input is read, and the end record holds what is known after it
(size and checksum of the original). A writer can therefore stream: it never seeks back and never needs the whole input
in memory.

All integers are little-endian or LEB128. There are no floats anywhere in the format: real-valued parameters are stored
as integers with their scale stated in the definition, because the decoder must reconstruct them bit-exactly.

## 2. Sections (TLV)

```
section := u16le tag  u8 flags  varint length  payload[length]
flags   := bit 0 = CRITICAL, bits 1..7 reserved (0)
varint  := LEB128 unsigned, at most 10 bytes, value below 2^64
string  := varint length + UTF-8
```

- A reader that meets an unknown section **without** the CRITICAL flag skips it. This is how newer writers add optional
  information, such as statistics, the source file name, or hints.
- A reader that meets an unknown section **with** the CRITICAL flag must refuse the file ("written by a newer version").
  Anything that changes how the bits must be decoded is CRITICAL.
- A section tag appears at most once in a list. Sections may appear in any order, except that `FORMAT_VERSION` comes
  first in the header.
- A known section must be consumed exactly: trailing bytes inside it are an error.

### Header sections

| tag | name | crit | payload |
| --- | --- | --- | --- |
| 0x0001 | FORMAT_VERSION | yes | varint version (0 = draft) |
| 0x0002 | NUMERICS | yes | string: id of the integer arithmetic spec, e.g. `numerics-1-draft`, later `numerics-1` |
| 0x0003 | MODEL | yes | string HF repository, string exact revision (commit hash), 32 bytes SHA-256 of `model.safetensors` |
| 0x0004 | TOKENIZER | yes | 32 bytes SHA-256 of `tokenizer.json` |
| 0x0010 | LAYOUT | yes | varint block size, varint max streams per block, varint max tokens per stream |
| 0x0011 | CONTEXT | yes | varint attention window, varint sink count, varint attention variant (8 or 16) |
| 0x0012 | PREDICTOR | yes | varint count, then count x (string key, signed varint value) |
| 0x0013 | CODER | yes | varint coder id (1 = `rc56`), varint CDF total bits (24), varint minimum count (1) |
| 0x0030 | CREATOR | no | string: tool name and version (informational) |

- **LAYOUT** values are upper bounds that every block must respect. A decoder may size its buffers and the model's
  position table from them before it has seen any block, and it rejects a block that exceeds them.
  Block size is in bytes of original data.
- **CONTEXT**: the attention window `W` and sink count `S` of NUMERICS.md (default 2048 and 4), and the numerics-1
  attention variant: 8 = int8 Q/K/V with 16-bit probabilities (default), 16 = int16 Q/K/V with 15-bit probabilities.
- **PREDICTOR** describes everything between the model's logits and the coded counts. An empty list means "the LLM
  alone": the counts are `cdf_counts(logits)`. Every key is critical: a reader refuses a key it does not know.
  Keys of draft v0:

  | key | value | meaning |
  | --- | --- | --- |
  | `adaptive_head_shift` | k in 1..=24 | adaptive head with learning rate 2^-k (NUMERICS.md appendix A). Absent = off. |

  There is no n-gram model, mixer or confidence skip in this format (the ablation in the research notebook showed they
  do not help; see section 8).
- **CODER**: the entropy coder and the shape of the count tables it is given.

### End record sections

| tag | name | crit | payload |
| --- | --- | --- | --- |
| 0x0020 | ORIGINAL | yes | varint original size in bytes, u8 checksum algorithm id (1 = BLAKE3-256), 32 bytes checksum |
| 0x0021 | TOTALS | yes | varint block count, varint token count of all blocks |

A reader checks TOTALS and the original size against the blocks it walked.

### Checksums: choice

- **Whole original: BLAKE3-256** (algorithm id 1). It is cryptographically strong, so collisions are practically impossible,
  and it catches deliberate tampering as well as accidents. It is very fast (several GB/s with SIMD, and the input is about
  1000x smaller than the model work anyway), it is a single portable pure-Rust crate with identical output everywhere, and
  its tree mode suits parallel blocks. xxh3-128 is faster but not cryptographic, and checksum speed does not matter here.
- **Per block: xxh3-64** of the metadata, of the payload (checked before any model work, so damage is reported
  immediately and precisely) and of the decoded block bytes (so a wrong decode points to its block).
- **Header and end record: xxh3-64** of their section lists.

## 3. Blocks

The input is cut into consecutive blocks of at most `block size` bytes (default 4 MiB). Each block is independent: the
model and every adaptive state start from scratch, nothing refers to another block. Blocks can be decoded in any order
or in parallel, memory is bounded by the block size, and damage is confined to one block.

Where a block ends is the writer's choice (the reference writer ends a block after the last newline of its final
4 KiB when there is one, and never inside a UTF-8 character). A reader only relies on the lengths in the metadata.

```
meta := varint block_index                 0, 1, 2, ... in file order
        varint original_offset             sum of the original lengths of the previous blocks
        varint original_len                1 ..= block size
        u64le  xxh3_64(original bytes of the block)
        u64le  xxh3_64(payload)
        varint segment_count
        segment_count x varint (len << 1 | kind)      kind 0 = text, 1 = binary; len >= 1
        varint blob_method                 0 = raw, 1 = Brotli (RFC 7932)
        varint blob_raw_len                = sum of the binary segment lengths
        varint blob_stored_len             bytes of the blob in the payload; <= blob_raw_len
        varint stream_count                <= max streams per block
        stream_count x (varint token_count_i, varint byte_len_i)
        varint ext_len  ext[ext_len]       TLV sections (section 2 rules); none defined in v0

payload := blob[blob_stored_len]  stream_0[byte_len_0]  ...  stream_{N-1}[byte_len_{N-1}]
```

### Segments

The segments cover the block's bytes in order. Their lengths add up to `original_len`.

- A **binary** segment is copied from the blob. The blob is the concatenation of all binary segments of the block, in
  order, stored raw or as one Brotli stream. A writer uses Brotli only if it is strictly smaller.
- A **text** segment is the concatenation of the byte strings of its tokens (section 4). The block's token sequence is
  the concatenation of the tokens of its text segments, in order. A text segment ends exactly at a token boundary: the
  decoder takes tokens until the segment length is reached, and it is an error if a token would cross the segment end.

Which bytes become text is the writer's choice. The reference writer codes as text every run of valid UTF-8 that is long
enough to be worth it (`segment.rs`), then checks that the tokens reproduce the bytes exactly and moves anything that does
not survive that check (characters the tokenizer has no token for) into binary segments. Losslessness therefore never
depends on the tokenizer: invalid UTF-8, control characters, CRLF and arbitrary binary data all round-trip.

### Streams

The block's token sequence of `n` tokens is split into `N = stream_count` contiguous streams. Stream `i` holds
`token_count_i` tokens; the reference writer uses tokens `[floor(i*n/N), floor((i+1)*n/N))`, so the streams of a block have
the same length to within one token. `N` is per block: the writer picks it from the block's token count (one stream per
`min-stream-tokens`, at most `streams`, and more if a stream would exceed the header's token bound).

Each stream is coded independently:
- the model starts with an empty context and is fed the BOS token of the model (token 0 for SmolLM2) at position 0;
- token `j` of the stream is predicted from position `j` (BOS and the stream's tokens `0..j-1`), with the sliding window
  and sinks of the CONTEXT section;
- the counts for that position (PREDICTOR section) and the token are given to the coder (CODER section);
- the stream's bytes are the coder's output for its `token_count_i` symbols.

Because the streams are independent, a decoder advances all of them one token per step with a single batched model
call. It may also decode them in smaller groups (less memory) with the same result. A stream has at least one token.

Token counts obey `sum(token_count_i) <= (bytes of text in the block)`, because a token is at least one byte.

## 4. Tokens

A token id maps to a fixed byte string, derived from `tokenizer.json` (identified by the TOKENIZER section):
- an added (special) token maps to the UTF-8 bytes of its content, e.g. `<|endoftext|>`;
- any other token maps to its vocabulary string with every character replaced by the byte it stands for in the
  byte-level BPE alphabet (GPT-2 `bytes_to_unicode`: the characters U+0021..U+007E, U+00A1..U+00AC and U+00AE..U+00FF
  stand for the byte of the same value, and the 68 remaining bytes, in increasing order, are U+0100..U+0143).

Decoding text is concatenation of these byte strings. The decoder does not run the tokenizer, and a token may end in
the middle of a UTF-8 character. The encoder may use any tokenization whose byte strings concatenate to the text.

## 5. Reading a file

1. Check the magic, read and verify the header. Refuse unknown format versions, numerics, models, critical sections,
   predictor keys and coder ids, each with its own message.
2. Walk the blocks: verify each metadata checksum, check the metadata against the header bounds, verify the payload
   checksum. Read the end record and check it against the blocks. The reference reader does this for the whole file
   before it loads the model, so a truncated or damaged file is reported at once, with the block and its original byte
   range.
3. For each block: unpack the blob, decode the streams, rebuild the bytes from the segments, and verify the block
   checksum. A mismatch here with an intact payload means the decoder's model or numerics differ from the encoder's.
4. Verify the BLAKE3 of the whole output.

Limits a reader enforces in draft v0: header and end record at most 1 MiB, block metadata at most 64 MiB, block size at
most 2^30, at most 4096 streams per block, at most 2^24 tokens per stream, stream length at most `3 * tokens + 8` bytes.

## 6. Versioning and compatibility guarantee

1. **A released format version or numerics version is frozen forever.** Any change to how bits are produced or interpreted
   gets a new version number, never a silent edit. That includes a table entry, a rounding rule, a kernel's semantics, a
   predictor default stored implicitly, or the coder.
2. **The decoder keeps every released version.** `container.rs` holds a registry (`SUPPORTED_FORMATS`, `SUPPORTED_NUMERICS`).
   Old numerics implementations stay in the code base and are selected by the header.
3. **Golden files**: for every released (format, numerics) pair, `tests/golden/` holds small `.tnc` files plus their
   originals. CI must decode them byte-identically on every backend and platform in the test matrix (CPU x86/ARM,
   Vulkan NVIDIA/AMD/Intel/lavapipe, Metal, DX12). It must also re-encode the originals and get identical bytes, since the
   encoder is deterministic too. (The mechanism exists; today's files are draft goldens.)
4. **Models stay available**: every model referenced by a released version is pinned by repository, revision and SHA-256
   in the tool's registry, and mirrored in our own Hugging Face repository so decoding never depends on a third party
   keeping a revision online. The downloader verifies the SHA-256 before use, and the tool verifies it on every run.
5. Draft files (format version 0, numerics `prov-*` or `*-draft`) are exempt and may become unreadable.

Note on encoder determinism: the token streams depend only on the model, the numerics and the encoder settings. The
Brotli blob depends on the Brotli encoder (`brotli` crate, pinned in `Cargo.lock`). Any conforming Brotli decoder reads it,
but a different encoder version may produce different (equally valid) blob bytes.

## 7. Open points (to settle before v1)

- **Fixed overhead.** Header, block metadata and end record take about 340 bytes for a single-block file (header 226,
  of which the model identification is 104 and the tokenizer hash 36). On a small file that is visible in the
  whole-file ratio. A compact form is possible (revision as 20 raw bytes, a registry id instead of repository + hashes)
  at the cost of being less self-describing.
- **Block size and stream count defaults** (4 MiB, 32 streams, one stream per 4096 tokens): see the measurements in the
  research notebook. Every stream start costs context.
- Whether streams or blocks may share a warm-up prefix (better ratio, but less independent).
- A per-segment choice between the model and Brotli for text the model predicts badly (base64, hex dumps).
- A text mode for valid text in other encodings (Latin-1, UTF-16), which is binary today.
- An optional block index in the end record for random access (the end record already has room for sections).
- Input from a pipe on decompression (the reference reader needs a seekable file for the up-front scan).

## 8. Changes since draft v0 revision 1

Revision 1 was the header-only draft of the prototype phase (`tn-model/src/format.rs`). Revision 2 is the first complete
container. Format version stays 0 (draft); revision 1 files were never written.

| change | reason |
| --- | --- |
| ORIGINAL (size + BLAKE3) moved from the header to the end record | lets the writer stream: the checksum is known only after the input has been read |
| end record is a TLV section list with a fixed 8-byte tail (`back`, `"1CNT"`) and a TOTALS section | extensible; found from the end of a seekable file; proves the file is complete |
| STREAMS section replaced by LAYOUT (block size, max streams, max tokens per stream, all upper bounds) | the stream count is per block; the bounds let a decoder allocate before reading blocks |
| WINDOW section replaced by CONTEXT, which adds the attention variant (8 / 16) | the variant changes the model output |
| ENSEMBLE section replaced by PREDICTOR; only key `adaptive_head_shift` | v1 predictor is the LLM alone; n-gram, mixer and confidence skip were dropped after the ablation |
| CODER section: coder id 1 = `rc56`, defined in CODER.md | the coder is now specified |
| block metadata has its own length and checksum, a segment list, a blob descriptor, and the payload checksum moved into it | text / binary segmentation; metadata is verified before its lengths are trusted |
| binary data: Brotli (method 1) or raw (method 0) per block | pure-Rust encoder and decoder, standardized bit stream |
| tokens are defined as byte strings (section 4); text is verified against them | exact round trip without depending on the tokenizer library's decoder |
| a block's token sequence is split into contiguous, equal-length streams | settled the "contiguous vs interleaved" open point: contiguous keeps each stream a normal text |
