# `.tnc` container format: draft v0

> **Status: DRAFT. Not frozen.** Anything here may change until the user approves format version 1.
> Files written in draft versions (format version 0) carry no compatibility promise.

This is the file format of the portable Rust/wgpu TurboNacrith. It is a new format. It is unrelated to Nacrith's NC05/NC06
and to the unpublished Python TurboNacrith prototype, and the Rust tool does not read those files.
File extension: **`.tnc`**.

The structures live in `crates/tn-model/src/format.rs`: magic, version registry, TLV section encoding, header, and block header.
This prototype phase implements the header and sections, not the full container.

## 1. Layout

```
file   := magic header block* end
magic  := "TNC1"                      4 bytes; the "1" names the format family and never changes
header := u32le header_len  section*  u64le xxh3_64(header sections)
block  := "TB" block_header payload
end    := "TE" u64le block_count  u32le xxh3_64(all block descriptors)
```

The format version number is not part of the magic. It is the first (critical) section of the header, so a reader can
always tell which version wrote a file and refuse it cleanly if it does not support that version.

## 2. Sections (TLV)

```
section := u16le tag  u8 flags  varint length  payload[length]
flags   := bit 0 = CRITICAL, bits 1..7 reserved (0)
varint  := LEB128 unsigned, at most 10 bytes
```

- A reader that meets an unknown section **without** the CRITICAL flag skips it. This is how newer writers add optional
  information, such as statistics, the source file name, or hints.
- A reader that meets an unknown section **with** the CRITICAL flag must refuse the file ("written by a newer version").
  Anything that changes how the bits must be decoded is CRITICAL.
- A section tag appears at most once unless its definition says otherwise. Sections may appear in any order, except that
  `FORMAT_VERSION` comes first.

Header sections of draft v0:

| tag | name | crit | payload |
| --- | --- | --- | --- |
| 0x0001 | FORMAT_VERSION | yes | varint version (0 = draft) |
| 0x0002 | NUMERICS | yes | string id of the integer arithmetic spec, e.g. `numerics-1-draft`, later `numerics-1` |
| 0x0003 | MODEL | yes | string HF repo, string exact revision (commit hash), 32 bytes SHA-256 of `model.safetensors` |
| 0x0004 | TOKENIZER | yes | 32 bytes SHA-256 of `tokenizer.json` |
| 0x0010 | STREAMS | yes | varint stream count, varint block size in bytes of original |
| 0x0011 | WINDOW | yes | varint attention window, varint sink count |
| 0x0012 | ENSEMBLE | yes | key/value list (string key, signed varint value, fixed-point where needed): n-gram order, mixer lr, adaptive head, skip threshold, warmup, ... |
| 0x0013 | CODER | yes | varint coder id, varint CDF total bits, varint probability floor |
| 0x0020 | ORIGINAL | yes | varint original size in bytes, u8 checksum algorithm id, checksum bytes |
| 0x0030 | CREATOR | no | string tool name/version (informational) |

Strings are `varint length + UTF-8`. All integers are little-endian or LEB128. There are no floats anywhere in the format:
real-valued parameters are stored as fixed point with their scale stated in the section definition, because the decoder must
reconstruct them bit-exactly.

### Checksums: choice

- **Whole original: BLAKE3-256** (algorithm id 1). It is cryptographically strong, so collisions are practically impossible,
  and it catches deliberate tampering as well as accidents. It is very fast (several GB/s with SIMD, and the input is about
  1000x smaller than the model work anyway), it is a single portable pure-Rust crate with identical output everywhere, and
  its tree mode suits parallel blocks. xxh3-128 is faster but not cryptographic, and checksum speed does not matter here.
- **Per block: xxh3-64** of the compressed payload (checked before any expensive model decoding, so corruption is reported
  immediately and precisely) and xxh3-64 of the decoded block bytes (checks the decoded result per block, so a failure
  points to the block).
- **Header: xxh3-64** of the header sections.

## 3. Blocks

Large inputs are cut into independent blocks (default block size in the `STREAMS` section, e.g. 1 MiB of original).
Each block resets all model and ensemble state, so blocks can be decoded in parallel, streamed with bounded memory, and
corruption is confined to one block.

```
block_header := varint block_index  varint original_offset  varint original_len
                varint token_count  varint stream_count
                stream_count x (varint token_count_i, varint byte_len_i)
                u64le xxh3_64(payload)  u64le xxh3_64(original block bytes)
payload      := stream_0 bytes ... stream_{k-1} bytes
```

A block may carry its own optional TLV extension list in a later version (reserved: a `varint ext_len` that is 0 in v0).
The end record allows a reader to check that no block is missing. A seekable reader may build an index by walking block
headers (payload lengths are known from the header).

## 4. Versioning and compatibility guarantee

1. **A released format version or numerics version is frozen forever.** Any change to how bits are produced or interpreted
   gets a new version number, never a silent edit. That includes a table entry, a rounding rule, a kernel's semantics, an
   ensemble default stored implicitly, or the coder.
2. **The decoder keeps every released version.** `format.rs` holds a registry (`SUPPORTED_FORMATS`, `SUPPORTED_NUMERICS`).
   Old numerics implementations stay in the code base and are selected by the header.
3. **Golden files**: for every released (format, numerics) pair, `tests/golden/` holds small `.tnc` files plus their
   originals. CI must decode them byte-identically on every backend and platform in the test matrix (CPU x86/ARM,
   Vulkan NVIDIA/AMD/Intel/lavapipe, Metal, DX12). It must also re-encode the originals and get identical bytes, since the
   encoder is deterministic too.
4. **Models stay available**: every model referenced by a released version is pinned by repo, revision and SHA-256, and
   mirrored in our own Hugging Face repository so decoding never depends on a third party keeping a revision online.
   The downloader verifies the SHA-256 before use.
5. Draft files (format version 0, numerics `prov-*` or `*-draft`) are exempt and may become unreadable.

## 5. Open points (to settle before v1)

- the exact ENSEMBLE / CODER parameter lists (depends on the Rust ensemble port);
- whether blocks may share a warm-up prefix (better ratio, but less independent);
- the default block size vs compression loss (state reset costs about the first ~100 tokens of each block);
- the multi-stream split inside a block (contiguous token ranges vs interleaving);
- a tokenizer-normalization guard (we tokenize raw bytes; non-UTF-8 input needs a byte fallback mode, which gets its own critical flag).
