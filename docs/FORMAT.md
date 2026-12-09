# `.tnc` container format: draft v0 (revision 3)

> **Status: DRAFT. Not frozen.** Anything here may change until format version 1 is released.
> Files written in draft versions (format version 0) carry no compatibility promise.

This is the file format of the portable Rust/wgpu TurboNacrith. It is a new format. It is unrelated to Nacrith's NC05/NC06
and to the unpublished Python TurboNacrith prototype, and the Rust tool does not read those files.
File extension: **`.tnc`**.

The implementation is `crates/tn-codec` (`container.rs` for the structures, `pipeline.rs` for reading and writing).
The entropy coder is specified in [CODER.md](CODER.md), the model arithmetic in [NUMERICS.md](NUMERICS.md).
Section 9 lists what changed since the first draft.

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
- A `.tnc` file holds either **one file** (the default, and the primary use) or an **archive** of files and folders
  (section 5). The extension is the same; the header says which (`CONTENT` section). Both use the same blocks: what the
  blocks code is called the *content* below. For a single file the content is the file's bytes.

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
| 0x0014 | CONTENT | yes | varint kind: 0 = single file, 1 = archive (section 5). Absent = single file. |
| 0x0030 | CREATOR | no | string: name and version of the encoder (informational). The reference library writes its own name (`tn 0.1.0`) whichever program calls it, so that the same input gives the same file from the command line and from the graphical front end |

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
  do not help; see section 9).
- **CODER**: the entropy coder and the shape of the count tables it is given.

### End record sections

| tag | name | crit | payload |
| --- | --- | --- | --- |
| 0x0020 | ORIGINAL | yes | varint original size in bytes, u8 checksum algorithm id (1 = BLAKE3-256), 32 bytes checksum |
| 0x0021 | TOTALS | yes | varint block count, varint token count of all blocks |
| 0x0022 | ENTRIES | yes | the file table of an archive (section 5). Present if and only if CONTENT kind = 1. |

A reader checks TOTALS and the original size against the blocks it walked. "Original" means the content: the bytes of
the single file, or the concatenated file bytes of an archive.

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
  order, stored with the method named by `blob_method`. This field is a codec id: 0 = raw, 1 = Brotli; a later format
  version can add methods, and a reader refuses a method it does not know.
  - Method 1: `blob[blob_stored_len]` is one complete Brotli stream as defined by RFC 7932 (window at most 2^24; no
    "large window" extension, no custom dictionary) that decodes to exactly `blob_raw_len` bytes. A reader stops
    inflating at `blob_raw_len + 1` bytes and treats any other length as corruption.
  - The encoder settings only affect the size, never whether a conforming decoder reproduces the bytes. The reference
    writer uses quality 11 and window bits `clamp(ceil(log2(blob_raw_len)), 16, 24)`, and falls back to method 0
    unless Brotli is strictly smaller.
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

## 5. Archives (draft)

An archive stores several files and folders in one `.tnc`, like tar. It is complementary to single-file compression
and costs a single file nothing: without a CONTENT section a file is a single file, exactly as before.

### Content stream

The *content* of an archive is the concatenation of the bytes of its regular files, in the order of the file table.
It is cut into blocks, segments and streams exactly like a single file (section 3). Consequences:
- Small files share blocks and streams. A 300-byte source file does not pay a cold start: the model's context simply
  continues from the previous file. (Each stream start costs about 30 bytes on English text, section 8.)
- Text files and binary files can be mixed freely: segmentation sends each part to the model or to Brotli.
- A file may span several blocks, and a block may hold many files. A token may straddle the end of one file and the
  start of the next: file boundaries are byte offsets in the content, nothing more.
- To extract one file a reader decodes only the blocks that overlap its byte range (`original_offset`,
  `original_len` of the block metadata).

ORIGINAL (end record) is the size and BLAKE3 of the whole content stream.

### File table (ENTRIES section of the end record)

The table is in the end record because sizes and checksums are final only after the files have been read, and the
end record is found from the end of the file without walking the blocks: listing an archive is immediate and needs no
model.

```
ENTRIES := varint entry_count
           varint method              0 = raw, 1 = Brotli (same ids and rules as blob_method)
           varint raw_len             length of the table before compression
           table bytes                to the end of the section

table   := entry*                     entry_count entries, in content order
entry   := u8 kind_flags              bits 0-1: type (0 = file, 1 = directory, 2 = symbolic link)
                                      bit 2: has mtime   bit 3: has Unix mode   bit 4: has Windows attributes
                                      bits 5-7: 0 (a reader refuses an entry with unknown bits)
           string path
           file only:    varint size, u64le xxh3_64(the file's bytes)
           symlink only: string target
           if bit 2:     signed varint seconds since 1970-01-01T00:00:00Z, varint nanoseconds (< 10^9)
           if bit 3:     varint mode          permission bits only (mode & 0o7777)
           if bit 4:     varint attributes    Windows FILE_ATTRIBUTE_* bits (READONLY 0x1, HIDDEN 0x2, SYSTEM 0x4, ARCHIVE 0x20)
```

- File `i` occupies content bytes `[o_i, o_i + size_i)` with `o_i` the sum of the sizes of the files before it.
  The sum of all sizes equals the ORIGINAL size. Directories, symbolic links and empty files occupy nothing.
- A directory entry is needed only for an empty directory or to carry a directory's time and mode: parent
  directories of any entry are implied.
- Times, modes and attributes are optional, entry by entry. A writer stores what its system has: Unix modes on
  Unix, attributes on Windows, the modification time on both; a reader applies what its system understands and
  ignores the rest (a mode means nothing on Windows, an attribute nothing on Unix: the read-only and executable
  bits therefore do not cross from one system to the other; a mapping between them is an open point). Because of
  these fields the same folder gives archives that differ by a few bytes on two systems or after a copy that
  changes the times. A writer can leave all three out (`tn compress --no-meta`, `WriteOptions::no_metadata`):
  the archive then depends only on names, link targets and contents and is byte-identical everywhere.
- The per-file checksum lets a reader verify a single extracted file and name the damaged file. (Blocks have their
  own checksums; the whole content has the BLAKE3.)
- Owner and group ids are not stored (not portable). Hard links, devices, sockets and extended attributes are not
  representable; a writer stores a hard link as a regular file and skips the others with a warning.
- Limits: at most 2^32 entries; `raw_len` at most 2^30; the end record of an archive may be up to 2^31 bytes
  (1 MiB for a single file).

### Paths (rules for writers and readers)

A path is UTF-8, relative, with `/` between components.
1. Not empty; at most 4,096 bytes; each component 1 to 255 bytes.
2. No leading `/`, no trailing `/`, no empty component, no component equal to `.` or `..`, no NUL byte.
3. No two entries have the same path. A directory entry comes before the entries inside it.
4. A writer on Windows converts `\` to `/` and drops the drive. A writer refuses a file name that is not valid
   Unicode (it reports it and continues with the other files unless told to stop).
A reader rejects an archive whose table breaks rules 1 to 3 before it writes anything.

### Extraction safety

A reader extracts below one destination directory and must never create or modify anything outside it:
1. Paths are joined to the destination component by component. Rules 1 and 2 already exclude absolute paths and `..`.
2. Before creating an entry, every existing parent component must be a real directory. If a component is a symbolic
   link (or a Windows reparse point), the reader refuses the entry: it never writes *through* a link, including
   one created by an earlier entry of the same archive.
3. A symbolic-link entry is created only if its target is relative and, resolved lexically from the link's own
   directory, stays inside the destination. Otherwise it is skipped with a warning. Readers may skip all links
   (the default on Windows).
4. Names the platform cannot represent safely are refused, not adapted silently: on Windows, components containing
   `\ : * ? " < > |` or control characters, ending in a dot or a space, or equal to a reserved device name (`CON`,
   `NUL`, `COM1`, ...). On case-insensitive file systems a reader refuses an entry that would overwrite a file
   created by an earlier entry of the same archive.
5. Existing files are not overwritten unless the user asked for it.
6. Mode bits are applied with setuid, setgid and sticky cleared unless the user asked to keep them. Times are set
   after the data is written, directory times and modes after their contents.
7. A file is complete only after its xxh3 matched. On an error or a cancellation the reader removes what this run
   created.

### Order of entries

The order is the writer's choice and is recorded by the table. It matters for size: neighbours share model context
and the Brotli window. The reference writer puts directories first, then links, then files sorted by (extension, path), so
files of one kind are adjacent and, within a kind, files of one folder. Open point: a content-based order (group
by detected language or by similarity) could do better.

### Status

Implemented in `tn-codec` (`archive.rs`): `tn compress DIR...` writes an archive, `tn decompress` extracts it with
the rules above, `tn info` lists it. Symbolic links are written and read on Unix only; Windows attributes are stored
and restored only on Windows. See the open points in section 8.

## 6. Reading a file

1. Check the magic, read and verify the header. Refuse unknown format versions, numerics, models, critical sections,
   predictor keys and coder ids, each with its own message.
2. Walk the blocks: verify each metadata checksum, check the metadata against the header bounds, verify the payload
   checksum. Read the end record and check it against the blocks. The reference reader does this for the whole file
   before it loads the model, so a truncated or damaged file is reported at once, with the block and its original byte
   range.
3. For each block: unpack the blob, decode the streams, rebuild the bytes from the segments, and verify the block
   checksum. A mismatch here with an intact payload means the decoder's model or numerics differ from the encoder's.
4. Verify the BLAKE3 of the whole content.
5. For an archive: read and check the file table first (step 2 gives the end record), then write the content into
   the files it describes, under the extraction rules of section 5, checking each file's xxh3.

Limits a reader enforces in draft v0: header and end record at most 1 MiB, block metadata at most 64 MiB, block size at
most 2^30, at most 4096 streams per block, at most 2^24 tokens per stream, stream length at most `3 * tokens + 8` bytes.

## 7. Versioning and compatibility guarantee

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

## 8. Open points (to settle before v1)

### Decisions already taken for format version 1 (not applied yet)

Format version 1 is not frozen and nothing below changes what this build writes (format version 0). These choices
were made for it (2026-12-09):

- **Predictor: the language model alone.** The adaptive head (`--adaptive-head`, NUMERICS.md appendix A) is not
  part of version 1: it gained at most 0.63 % on the measured texts and needs the logits on the host.
- **Attention: 8-bit (`att8`) only.** The int16 variant (`--att16`) gained about 0.07 % (0.92571 against 0.92503 bpb
  on alice29) for twice the KV memory and slower decoding.
- **Default stream cap: 32 streams per block.** This is encoder policy (the header carries only upper bounds), but it
  is the default version 1 ships with.

What remains open is listed below.

- **Fixed overhead.** Header, block metadata and end record take about 340 bytes for a single-block file (header 226,
  of which the model identification is 104 and the tokenizer hash 36). On a small file that is visible in the
  whole-file ratio. A compact form is possible (revision as 20 raw bytes, a registry id instead of repository + hashes)
  at the cost of being less self-describing.
- **Block size and stream count defaults** (4 MiB, at most 32 streams, one stream per 4096 tokens). These are encoder
  policy, not format: the header only carries upper bounds, and a decoder that cannot step all streams of a block
  together steps them in groups. Every stream start costs about 30 bytes of context (20 to 38 measured) plus 4 bytes
  of metadata, and streams are what makes decompression fast. Measured (research notebook, 2026-12-09): one stream
  per 2048 tokens costs 1.4 to 1.8 % on 50 to 150 KB texts and cuts their decompression time by a third to a half;
  64 streams instead of 32 on 1 MB of Wikipedia text cost 1.1 % and cut it by 35 %. Still to decide before v1: the
  density (4096 or 2048 tokens per stream); the cap is decided (32, see above).
- Whether streams or blocks may share a warm-up prefix (better ratio, but less independent).
- A per-segment choice between the model and Brotli for text the model predicts badly (base64, hex dumps).
- A text mode for valid text in other encodings (Latin-1, UTF-16), which is binary today.
- An optional block index in the end record for random access (the end record already has room for sections).
- Input from a pipe on decompression (the reference reader needs a seekable file for the up-front scan).
- Archives: a content-based entry order; priming the model with a file's name or type at its start; storing the
  original file name and time for a single file (an optional section); one digest over table and content for signing;
  whether tiny text files (below the 64-byte text threshold when isolated) should be joined before segmentation
  (today a small text file between binary files is stored with Brotli).

## 9. Changes since draft v0 revision 1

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

Revision 3 (same day):

| change | reason |
| --- | --- |
| CONTENT header section and ENTRIES end-record section: tar-style archives in the same `.tnc` extension (section 5) | folders and several files in one container; a single file is unchanged and pays nothing |
| Brotli blob: decoder requirements stated normatively, encoder settings informatively; `blob_method` named a codec id | the stored stream is standard, the encoder is free |
| end record size limit depends on the content kind | the file table of a large archive does not fit 1 MiB |
