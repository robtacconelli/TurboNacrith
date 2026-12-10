# `.tnc` container format: version 1 (frozen)

> **Status: frozen on 2026-12-10, first written by release 0.2.0-preview.1.** This document is normative for
> format version 1. Every later release reads files of format version 1. Draft files (format version 0, written
> by 0.1.0-preview.1, and today by `--att16` or `--adaptive-head`) are described in appendix A; they carry no
> compatibility promise.

This is the file format of the portable Rust/wgpu TurboNacrith. It is unrelated to Nacrith's NC05/NC06 and to the
unpublished Python TurboNacrith prototype, and the Rust tool does not read those files. File extension: **`.tnc`**.

The reference implementation is `crates/tn-codec` (`container.rs` for the structures, `pipeline.rs` for reading and
writing, `archive.rs` for archives). The entropy coder is specified in [CODER.md](CODER.md) (coder id 1, `rc56`),
the model arithmetic in numerics-1 (docs/NUMERICS.md). Section 9 lists what changed on the way to version 1.

"Must", "must not" and "may" are used in their usual normative sense. A reader of format version 1 must accept every
file that follows the rules and stays within the limits of section 6, and must refuse anything beyond, each problem
with its own message. A writer must write only such files.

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
- The format version is not part of the magic. It is the first section of the header, so a reader can always tell
  which version wrote a file and refuse it cleanly if it does not support that version.
- An empty input gives a file with a header, no block, and an end record.
- A `.tnc` file holds either **one file** (the default, and the primary use) or an **archive** of files and folders
  (section 5). The header says which (`CONTENT` section). Both use the same blocks: what the blocks code is called the
  *content* below. For a single file the content is the file's bytes.

The header holds only what is known before the input is read, and the end record holds what is known after it (size
and checksum of the original). A writer can therefore stream: it never seeks back and never needs the whole input in
memory.

### Integers and checksums

- `u8`, `u16le`, `u32le`, `u64le`: unsigned, little-endian.
- `varint`: unsigned LEB128. 7 bits per byte, least significant group first, bit 7 set on every byte but the last. At
  most 10 bytes, value below 2^64 (the 10th byte is 0 or 1). **Format version 1: the shortest form only**: a varint
  of more than one byte must not end with the byte `0x00`; a reader refuses it.
- `svarint` (signed): the zigzag mapping `u = (v << 1) xor (v >> 63)` (arithmetic shift) of a signed 64-bit `v`,
  stored as a varint. 0, -1, 1, -2, ... become 0, 1, 2, 3, ...
- `string`: varint byte length, then that many bytes of UTF-8. A reader refuses invalid UTF-8.
- `xxh3_64`: XXH3, 64-bit variant, seed 0, the default secret (as `XXH3_64bits()` of the reference C library and
  `xxhash_rust::xxh3::xxh3_64`). Stored as u64le.
- BLAKE3-256: the BLAKE3 hash with 32 bytes of output, default mode (no key, no context string).

There are no floats anywhere in the format: real-valued parameters are integers with their scale stated in the
definition, because the decoder must reconstruct them bit-exactly.

## 2. Sections (TLV)

```
section := u16le tag  u8 flags  varint length  payload[length]
flags   := bit 0 = CRITICAL, bits 1..7 reserved
```

- **Reserved flag bits must be 0.** A reader of format version 1 refuses a section with a reserved bit set.
- A reader that meets an unknown section **without** the CRITICAL flag skips it. This is how later writers of version 1
  add optional information (section 7, extension points).
- A reader that meets an unknown section **with** the CRITICAL flag must refuse the file ("written by a newer
  version"). Anything that changes how the bits must be decoded is CRITICAL and needs a new format version.
- A known section is identified by its tag alone: its CRITICAL flag is not checked. A writer sets the flag as the
  tables below say.
- A section tag appears at most once in a list. Sections may appear in any order, except that `FORMAT_VERSION` comes
  first in the header.
- A known section must be consumed exactly: trailing bytes inside it are an error.

### Header sections

| tag | name | crit | payload (format version 1) |
| --- | --- | --- | --- |
| 0x0001 | FORMAT_VERSION | yes | varint: 1 |
| 0x0002 | NUMERICS | yes | string: `numerics-1` |
| 0x0003 | MODEL | yes | string HF repository, string exact revision (commit hash), 32 bytes SHA-256 of `model.safetensors` (section 4) |
| 0x0004 | TOKENIZER | yes | 32 bytes SHA-256 of `tokenizer.json` |
| 0x0010 | LAYOUT | yes | varint block size, varint max streams per block, varint max tokens per stream |
| 0x0011 | CONTEXT | yes | varint attention window: 2048, varint sink count: 4, varint attention variant: 8 |
| 0x0012 | PREDICTOR | yes | varint count, then count x (string key, svarint value). Format version 1: count 0 (an empty list) |
| 0x0013 | CODER | yes | varint coder id: 1 (`rc56`), varint CDF total bits: 24, varint minimum count: 1 |
| 0x0014 | CONTENT | yes | varint kind: 1 = archive (section 5). Absent = single file. |
| 0x0030 | CREATOR | no | string: name and version of the encoder (informational), e.g. `tn 0.2.0-preview.1`. The reference library writes its own name and version whichever program calls it, so that the same input gives the same file from the command line and from the graphical front end |

All sections but CONTENT and CREATOR are required. In format version 1:

- **NUMERICS** must be `numerics-1` (docs/NUMERICS.md). Format version 1 pairs with no other numerics. A name the
  reader does not implement is refused as "not implemented"; a name it implements that does not belong to the
  file's format version (for example `numerics-1-draft`) is refused as such.
- **LAYOUT** values are upper bounds that every block must respect. A decoder may size its buffers and the model's
  position table from them before it has seen any block, and it refuses a block that exceeds them. Block size is in
  bytes of original data. Ranges: section 6.
- **CONTEXT**: the attention window `W` = 2048 keys and `S` = 4 sinks of numerics-1 (docs/NUMERICS.md), and the
  attention variant 8 = int8 Q/K/V with 16-bit probabilities. A reader refuses any other value.
- **PREDICTOR** describes everything between the model's logits and the coded counts. In format version 1 it is the
  empty list: "the LLM alone", the counts are `cdf_counts(logits)` of numerics-1. A reader refuses a list with any
  key. (The draft key `adaptive_head_shift` is in appendix A.)
- **CODER**: the entropy coder and the shape of the count tables it is given. Only coder id 1 with total 2^24 and
  minimum count 1 exists.
- **CONTENT**: a writer omits it for a single file. A reader of format version 1 refuses an explicit `CONTENT = 0`,
  and refuses kinds other than 1.

### End record sections

| tag | name | crit | payload |
| --- | --- | --- | --- |
| 0x0020 | ORIGINAL | yes | varint original size in bytes, u8 checksum algorithm id (1 = BLAKE3-256), 32 bytes checksum |
| 0x0021 | TOTALS | yes | varint block count, varint token count of all blocks |
| 0x0022 | ENTRIES | yes | the file table of an archive (section 5). Present if and only if CONTENT kind = 1. |

ORIGINAL and TOTALS are required. A reader checks TOTALS and the original size against the blocks it walked.
"Original" means the content: the bytes of the single file, or the concatenated file bytes of an archive. A reader
refuses a checksum algorithm id other than 1.

### Checksums: choice

- **Whole original: BLAKE3-256** (algorithm id 1). It is cryptographically strong, so it catches deliberate tampering
  as well as accidents. It is fast, portable, and a single pure-Rust crate with identical output everywhere.
- **Per block: xxh3-64** of the metadata, of the payload (checked before any model work, so damage is reported
  immediately and precisely) and of the decoded block bytes (so a wrong decode points to its block).
- **Header and end record: xxh3-64** of their section lists.

## 3. Blocks

The input is cut into consecutive blocks of at most `block size` bytes. Each block is independent: the model and every
adaptive state start from scratch, nothing refers to another block. Blocks can be decoded in any order or in parallel,
memory is bounded by the block size, and damage is confined to one block.

Where a block ends is the writer's choice (the reference writer ends a block after the last newline of its final
4 KiB when there is one, and never inside a UTF-8 character). A reader only relies on the lengths in the metadata.

```
meta := varint block_index                 0, 1, 2, ... in file order
        varint original_offset             sum of the original lengths of the previous blocks
        varint original_len                1 ..= block size
        u64le  xxh3_64(original bytes of the block)
        u64le  xxh3_64(payload)
        varint segment_count               <= original_len
        segment_count x varint (len << 1 | kind)      kind 0 = text, 1 = binary; len >= 1
        varint blob_method                 0 = raw, 1 = Brotli (RFC 7932)
        varint blob_raw_len                = sum of the binary segment lengths
        varint blob_stored_len             bytes of the blob in the payload; <= blob_raw_len (= for raw)
        varint stream_count                <= max streams per block
        stream_count x (varint token_count_i, varint byte_len_i)
        varint ext_len  ext[ext_len]       TLV sections (section 2 rules): the block extension

payload := blob[blob_stored_len]  stream_0[byte_len_0]  ...  stream_{N-1}[byte_len_{N-1}]
```

The block extension `ext` is a section list. Format version 1 defines no section in it: a reader skips non-critical
sections there and refuses critical ones. The metadata must be consumed exactly.

### Segments

The segments cover the block's bytes in order. Their lengths add up to `original_len`.

- A **binary** segment is copied from the blob. The blob is the concatenation of all binary segments of the block, in
  order, stored with the method named by `blob_method`. A reader refuses a method other than 0 and 1.
  - Method 0: the blob is stored as is (`blob_stored_len = blob_raw_len`).
  - Method 1: `blob[blob_stored_len]` is exactly one complete Brotli stream as defined by RFC 7932 (window at most
    2^24; no "large window" extension, no custom dictionary) that decodes to exactly `blob_raw_len` bytes. **No byte
    may follow the end of the stream** inside `blob_stored_len`: a reader of format version 1 refuses such a blob, and
    a stream that uses the large-window extension. A reader stops inflating at `blob_raw_len + 1` bytes and treats any
    other length as corruption.
  - The encoder settings only affect the size, never whether a conforming decoder reproduces the bytes. The reference
    writer uses quality 11 and window bits `clamp(ceil(log2(blob_raw_len)), 16, 24)`, and falls back to method 0
    unless Brotli is strictly smaller.
- A **text** segment is the concatenation of the byte strings of its tokens (section 4). The block's token sequence is
  the concatenation of the tokens of its text segments, in order. A text segment ends exactly at a token boundary: the
  decoder takes tokens until the segment length is reached, and it is an error if a token would cross the segment end,
  if a token has no byte string, or if tokens are left over at the end of the block.

Which bytes become text is the writer's choice. The reference writer codes as text every run of valid UTF-8 that is long
enough to be worth it (`segment.rs`), then checks that the tokens reproduce the bytes exactly and moves anything that does
not survive that check (characters the tokenizer has no token for) into binary segments. Losslessness therefore never
depends on the tokenizer: invalid UTF-8, control characters, CRLF and arbitrary binary data all round-trip.

### Streams

The block's token sequence of `n` tokens is split into `N = stream_count` contiguous streams. Stream `i` holds
`token_count_i` tokens (at least one); the streams together hold the block's tokens in order. Which split the writer
uses is its choice; the reference writer uses tokens `[floor(i*n/N), floor((i+1)*n/N))`, so the streams of a block have
the same length to within one token, and picks `N` from the block's token count (one stream per `min-stream-tokens`,
at most `streams`, and more if a stream would exceed the header's token bound).

Each stream is coded independently:
- the model starts with an empty context and is fed the model's BOS token (section 4) at position 0;
- token `j` of the stream is predicted from position `j` (BOS and the stream's tokens `0..j-1`), with the window of
  2048 and the 4 sinks of numerics-1;
- the counts for that position are `cdf_counts` of the logits (numerics-1), and the token is coded with them by the
  coder of the CODER section;
- the stream's bytes are the coder's output for its `token_count_i` symbols.
- **Format version 1: every byte of a stream is read.** After the last symbol the decoder of CODER.md section 4 has
  read `7 + s` byte positions, `s` being the number of renormalization steps of the stream, and the encoder writes at
  most `s + 1` bytes. A reader refuses a stream longer than the positions its decoder has read. (This does not make a
  stream canonical: a reader does not check that the stream is the one the reference encoder writes. A stream that
  decodes to other tokens is caught by the block checksum.)

Because the streams are independent, a decoder advances all of them one token per step with a single batched model
call. It may also decode them in smaller groups (less memory) with the same result.

The token count of a block is at most the number of bytes of its text segments, because every token of the model of
format version 1 has at least one byte (section 4). A reader refuses a block with more tokens, or with tokens but no
text, or with text but no tokens.

## 4. Tokens and the model

### Models of format version 1

Format version 1 knows one model. The MODEL and TOKENIZER sections must name it exactly; a reader refuses any other.

| | SmolLM2-135M |
| --- | --- |
| repository | `HuggingFaceTB/SmolLM2-135M` (Hugging Face) |
| revision | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| `model.safetensors` | 269,060,552 bytes, SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| `tokenizer.json` | 2,104,556 bytes, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| `config.json` | 704 bytes, SHA-256 `1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843` |
| vocabulary size `V` | 49,152 |
| BOS id | 0 (`<\|endoftext\|>`) |
| token table | 49,152 byte strings of 1 to 81 bytes; canonical serialization 381,519 bytes, SHA-256 `40821e310608a0fa7784fe22e31aae4ccf09a7e571249b278746385e8e8ddeb3` |

The header carries the repository, the revision and the SHA-256 of the weights and of the tokenizer. The
configuration file is pinned by the tool's registry (`crates/tn-runtime/src/model_store.rs`) and checked with the other
two files. `crates/tn-runtime/tests/model_table.rs` checks this table against the registry and the token table against
`tokenizer.json`.

### Token table

A token id maps to a fixed byte string, derived from `tokenizer.json` alone:

- `V` is 1 + the largest id in `model.vocab` and `added_tokens`. Every id `0..V` is considered.
- If `added_tokens` has an entry with this id, the byte string is the UTF-8 bytes of its `content` (for example
  `<|endoftext|>`).
- Otherwise, if `model.vocab` maps a string to this id, the byte string is that string with every character replaced
  by the byte it stands for in the byte-level BPE alphabet (GPT-2 `bytes_to_unicode`): the characters U+0021..U+007E,
  U+00A1..U+00AC and U+00AE..U+00FF stand for the byte of the same value, and the 68 remaining bytes, in increasing
  order, are U+0100..U+0143.
- Otherwise, or if the string has a character outside that alphabet, the id has no byte string and cannot appear in a
  stream. (The model of version 1 has no such id.)

Canonical serialization of the table, for its SHA-256: for each id `0..V` in order, the varint length of its byte
string, then the bytes (length 0 for an id without one).

Decoding text is concatenation of these byte strings. The decoder does not run the tokenizer, and a token may end in
the middle of a UTF-8 character. The encoder may use any tokenization whose byte strings concatenate to the text.

## 5. Archives

An archive stores several files and folders in one `.tnc`, like tar. It costs a single file nothing: without a
CONTENT section a file is a single file.

### Content stream

The *content* of an archive is the concatenation of the bytes of its regular files, in the order of the file table.
It is cut into blocks, segments and streams exactly like a single file (section 3). Consequences:
- Small files share blocks and streams. A 300-byte source file does not pay a cold start: the model's context simply
  continues from the previous file.
- Text files and binary files can be mixed freely: segmentation sends each part to the model or to Brotli.
- A file may span several blocks, and a block may hold many files. A token may straddle the end of one file and the
  start of the next: file boundaries are byte offsets in the content, nothing more.
- To extract one file a reader decodes only the blocks that overlap its byte range (`original_offset`,
  `original_len` of the block metadata).

ORIGINAL (end record) is the size and BLAKE3 of the whole content stream.

### File table (ENTRIES section of the end record)

The table is in the end record because sizes and checksums are final only after the files have been read, and the end
record is found from the end of the file without walking the blocks: listing an archive is immediate and needs no
model.

```
ENTRIES := varint entry_count
           varint method              0 = raw, 1 = Brotli (same ids and rules as blob_method, section 3)
           varint raw_len             length of the table before compression
           table bytes                to the end of the section

table   := entry*                     entry_count entries, in content order
entry   := u8 kind_flags              bits 0-1: type (0 = file, 1 = directory, 2 = symbolic link)
                                      bit 2: has mtime   bit 3: has Unix mode   bit 4: has Windows attributes
                                      bits 5-7: 0
           string path
           file only:    varint size, u64le xxh3_64(the file's bytes)
           symlink only: string target
           if bit 2:     svarint seconds, varint nanoseconds (< 10^9)
           if bit 3:     varint mode          permission bits only: <= 0o7777
           if bit 4:     varint attributes    Windows FILE_ATTRIBUTE_* bits, < 2^32 (READONLY 0x1, HIDDEN 0x2, SYSTEM 0x4, ARCHIVE 0x20)
```

- A reader refuses type 3 and set bits 5-7 ("written by a newer version"). The table must be consumed exactly, and
  `entry_count` entries must be read.
- The modification time is `seconds + nanoseconds / 10^9` seconds after 1970-01-01T00:00:00Z (UTC, leap seconds not
  counted): `seconds` is the floor of the time in seconds (negative before 1970) and `nanoseconds` the remainder, so
  0.5 s before 1970 is seconds -1, nanoseconds 500,000,000.
- Format version 1: a reader refuses a mode above 0o7777 and attributes of 2^32 or more.
- File `i` occupies content bytes `[o_i, o_i + size_i)` with `o_i` the sum of the sizes of the files before it.
  The sum of all sizes equals the ORIGINAL size. Directories, symbolic links and empty files occupy nothing; an empty
  file has the xxh3_64 of no bytes. Only files have a size and a checksum.
- A directory entry is needed only for an empty directory or to carry a directory's time and mode: parent
  directories of any entry are implied.
- Times, modes and attributes are optional, entry by entry. A writer stores what its system has: Unix modes on Unix,
  attributes on Windows, the modification time on both; a reader applies what its system understands and ignores the
  rest (the read-only and executable bits do not cross from one system to the other). Because of these fields the
  same folder gives archives that differ by a few bytes on two systems or after a copy that changes the times. A
  writer can leave all three out (`tn compress --no-meta`, `WriteOptions::no_metadata`): the archive then depends only
  on names, link targets and contents.
- The per-file checksum lets a reader verify a single extracted file and name the damaged file.
- Owner and group ids are not stored. Hard links, devices, sockets and extended attributes are not representable; the
  reference writer stores a hard link as a regular file and skips the others with a warning.
- Limits: section 6.

### Paths (rules for writers and readers)

A path is UTF-8, relative, with `/` between components.
1. Not empty; at most 4,096 bytes; each component 1 to 255 bytes.
2. No leading `/`, no trailing `/`, no empty component, no component equal to `.` or `..`, no NUL byte.
3. No two entries have the same path (compared byte for byte). A directory entry comes before the entries inside it.
   A path that is a file or a link must not be the parent of another entry.
4. A writer on Windows converts `\` to `/` and drops the drive. A writer refuses a file name that is not valid
   Unicode (it reports it and continues with the other files unless told to stop).

A reader refuses an archive whose table breaks rules 1 to 3 before it writes anything.

### Extraction safety

A reader extracts below one destination directory and must never create or modify anything outside it. These rules
apply to every format version:
1. Paths are joined to the destination component by component. Rules 1 and 2 already exclude absolute paths and `..`.
2. Before creating an entry, every existing parent component must be a real directory. If a component is a symbolic
   link (or a Windows reparse point), the reader refuses the entry: it never writes *through* a link, including
   one created by an earlier entry of the same archive.
3. A symbolic-link entry is created only if its target (a) is not empty and contains no NUL, `\` or `:`, (b) is
   relative, (c) resolved lexically from the link's own directory, never goes above the destination, and (d) does
   not pass through a link: no component of that lexical path that is followed by another component may be a
   symbolic link of the archive (paths compared without regard to case) or a link that exists at the destination.
   Otherwise the link is skipped with a warning. Rule (d) is needed: with `dir d`, `d/up -> ..` and
   `esc -> d/up/..`, the lexical path of `esc` is `d`, but the system resolves `d/up` to the destination first and
   `..` from there to the directory above it. Readers may skip all links (the reference reader does on Windows).
4. Names the platform cannot represent safely are refused, not adapted silently: on Windows, components containing
   `\ : * ? " < > |` or control characters, ending in a dot or a space, or equal to a reserved device name (`CON`,
   `NUL`, `COM1`, ...). On case-insensitive file systems a reader refuses an entry that would overwrite a file
   created by an earlier entry of the same archive.
5. Existing files are not overwritten unless the user asked for it.
6. Mode bits are applied with setuid, setgid and sticky cleared unless the user asked to keep them. Times are set
   after the data is written, directory times and modes after their contents.
7. A file is complete only after its xxh3 matched. On an error or a cancellation the reader removes what this run
   created.

Known limit: rule 4 compares names by case only. Two names that differ only in Unicode normalization (NFC and NFD, as
macOS file systems treat them) are not detected as the same name; with `--force` the second one can replace the file
of the first on such a file system. Nothing outside the destination is affected.

### Order of entries

The order is the writer's choice and is recorded by the table. It matters for size: neighbours share model context
and the Brotli window. The reference writer puts directories first, then links, then files sorted by (extension, path),
so files of one kind are adjacent and, within a kind, files of one folder.

## 6. Reading a file, and limits

1. Check the magic, read and verify the header. Refuse unknown format versions, numerics, models, critical sections,
   predictor keys and coder ids, each with its own message.
2. Walk the blocks: verify each metadata checksum, check the metadata against the header bounds, verify the payload
   checksum. Read the end record and check it against the blocks. The reference reader does this for the whole file
   before it loads the model, so a truncated or damaged file is reported at once, with the block and its original
   byte range.
3. For each block: unpack the blob, decode the streams, rebuild the bytes from the segments, and verify the block
   checksum. A mismatch here with an intact payload means the decoder's model or numerics differ from the encoder's.
4. Verify the BLAKE3 of the whole content.
5. For an archive: read and check the file table first (step 2 gives the end record), then write the content into
   the files it describes, under the extraction rules of section 5, checking each file's xxh3.

### Limits of format version 1

A reader of format version 1 must accept every file within these limits and refuse anything beyond. A writer must
stay within them (the reference writer checks the header and end record sizes before it writes them, and refuses a
block size above 2^26 when it is given one).

| what | limit |
| --- | --- |
| varint | at most 10 bytes, value below 2^64, shortest form |
| header section list (`len` of the header) | at most 2^20 bytes |
| block size (LAYOUT) | 1 to 2^26 bytes; every block's `original_len` 1 to the block size |
| max streams per block (LAYOUT) | 1 to 4096; every block's `stream_count` at most this bound |
| max tokens per stream (LAYOUT) | 1 to 2^24; every stream's `token_count` 1 to this bound |
| tokens of a block | at most the bytes of its text segments; none if and only if it has no text |
| stream length `byte_len` | at most `3 * token_count + 8` bytes (a symbol costs at most 3 bytes of output, CODER.md) |
| segments | `segment_count` at most `original_len`, every length at least 1 |
| blob | `blob_stored_len` at most `blob_raw_len`, equal for method 0 |
| block metadata `meta_len` | at most 2^27 bytes (the metadata of a block of 2^26 bytes without extension stays below 2^26 + 2^16) |
| end record section list of a single file | at most 2^20 bytes |
| end record section list of an archive | at most 2^31 - 64 bytes |
| file table | at most 2^32 entries, `raw_len` at most 2^30 bytes, `entry_count` at most `raw_len` |
| paths | at most 4,096 bytes, components 1 to 255 bytes (section 5) |
| attention window and sinks (CONTEXT) | exactly 2048 and 4 |

A reader may allocate memory as the bytes of a file arrive; it must not reserve memory for sizes a file only claims.

## 7. Versioning and compatibility guarantee

1. **What is promised: decoding.** Every later release decodes every file of format version 1 that follows this
   document, to the bytes it was made from, on every backend it supports. A released format version or numerics
   version is frozen: any change to how bits are produced or interpreted gets a new version number, never a silent
   edit. That includes a table entry, a rounding rule, a kernel's semantics, an implicit default, or the coder.
2. **The decoder keeps every released version.** `container.rs` holds the registry (`SUPPORTED_FORMATS`,
   `SUPPORTED_NUMERICS`, and which numerics each format version takes). Old numerics implementations stay in the code
   base and are selected by the header.
3. **Golden files.** `tests/golden/v1/` holds `.tnc` files of format version 1 with their originals, among them a
   stream of 3,059 tokens (beyond the window of 2048) and hand-built files that use the optional parts of the format.
   CI decodes them byte-identically on every backend and platform in the test matrix. These files never change.
4. **Re-encoding is a regression test, not a promise.** Each release also checks that it re-encodes the originals of
   the golden files to the same bytes. That holds today, but the encoder's output depends on more than this document:
   the tokenizer library (`tokenizers`, which tokenization it picks), the Brotli encoder (`brotli`, pinned in
   `Cargo.lock`), the CREATOR string, and encoder policy such as where blocks end, how many streams a block gets, and
   the LAYOUT bounds the writer derives from the input length. A later release may write other (equally valid) bytes
   for the same input, and says so in its notes when it does.
5. **The model stays identifiable and checked.** The model of format version 1 is pinned by repository, revision and
   SHA-256 (section 4) in the tool's registry. The downloader checks the SHA-256 before a file is used, and the tool
   checks the three files again on every run, before the first job. Today the files come from the repository of the
   model's authors at that revision. A mirror under the project's control is planned and is not in place yet.
6. **Draft files** (format version 0, numerics `numerics-1-draft`, appendix A) are not covered. This release still
   reads the draft files of 0.1.0-preview.1; a later release may stop reading them.

### Policy for later versions

- A new critical section, predictor key, coder id, blob method, checksum algorithm, content kind, entry type or entry
  flag, or a new value where section 2 fixes one, needs a new format version.
- Format version 1 pairs only with `numerics-1`. New numerics come with a new format version.
- Within format version 1, a later writer may add only what a reader of version 1 skips: non-critical sections.

### Extension points

| where | how a later writer extends it | effect on a reader of version 1 |
| --- | --- | --- |
| header section list | a non-critical section with a new tag | skipped |
| end record section list | a non-critical section with a new tag (for example a block index) | skipped |
| block metadata extension `ext` | a non-critical section | skipped |
| any of these with the CRITICAL flag | needs a new format version | refused ("written by a newer version") |
| FORMAT_VERSION, NUMERICS, coder id, blob method, checksum algorithm id, content kind, predictor keys, entry type and flags | new values: a new format version | refused, each with its own message |

Tags in use: header 0x0001-0x0004, 0x0010-0x0014, 0x0030; end record 0x0020-0x0022. The block extension has none. A
new section takes a tag not in use in its list.

## 8. Not in format version 1

These were considered and are not part of version 1. Each would need a new format version, or is only a choice of the
writer, as marked.

Deferred to a later format version:
- **Compact model identification.** Header, block metadata and end record take about 340 bytes for a single-block
  file with the default CREATOR (header 230, of which the model identification is 104 and the tokenizer hash
  36). A registry id instead of repository and hashes would save most of it, at the cost of being less
  self-describing.
- **A warm-up prefix shared by streams or blocks** (better ratio on small streams, less independence).
- **A text mode for text in other encodings** (Latin-1, UTF-16), which is binary today.
- **Priming the model with a file's name or type** at its start in an archive.

Encoder policy (any writer of version 1 may choose differently; the header carries only upper bounds):
- Block size and stream counts: the reference writer uses 4 MiB blocks, at most 32 streams per block and one stream per
  4096 tokens. Every stream start costs about 30 bytes of context (20 to 38 measured) plus 4 bytes of metadata, and
  streams are what makes decompression fast. Measured (research notebook, 2026-12-09): one stream per 2048 tokens
  costs 1.4 to 1.8 % on 50 to 150 KB texts and cuts their decompression time by a third to a half; 64 streams
  instead of 32 on 1 MB of Wikipedia text cost 1.1 % and cut it by 35 %.
- Which text goes to the model and which to Brotli (for example text the model predicts badly, such as base64 or hex
  dumps): a writer may put any bytes in binary segments.
- The order of archive entries (a content-based order could do better), and whether tiny text files are joined before
  segmentation (today a small text file between binary files is stored with Brotli).
- On the reading side: input from a pipe (the reference reader needs a seekable file for the up-front scan), and a
  mapping between Unix modes and Windows attributes.

Possible later additions as non-critical sections (they fit format version 1, section 7):
- a block index in the end record, for random access;
- the original file name and time of a single file;
- one digest over the file table and the content, for signing;
- statistics and hints.

## 9. History

### Format version 1 (2026-12-10): changes from draft 0 revision 3

The bytes of a file are laid out as in draft 0 revision 3; what changed is which values are allowed and how strictly
they are read.

| change | reason |
| --- | --- |
| FORMAT_VERSION 1, NUMERICS `numerics-1` (the draft name was `numerics-1-draft`) | the frozen pair; version 1 takes no other numerics |
| CONTEXT fixed to window 2048, 4 sinks, attention variant 8; PREDICTOR empty | the frozen subset: the adaptive head gained at most 0.63 % on the measured texts and needs the logits on the host; int16 attention gained about 0.07 % (0.92571 against 0.92503 bpb on alice29) for twice the key/value memory and slower decoding |
| window above 2048 refused (also in version 0) | the integer bounds of the numerics hold up to 2048 keys; with 65,536 equal keys the AVX2 and the portable CPU code gave different results |
| block size at most 2^26 (draft: 2^30); block metadata at most 2^27 (draft: 2^26) | limits a reader can promise to accept; every block within the size fits the metadata limit |
| varints in the shortest form; reserved flag bits 0; no explicit CONTENT = 0 | one encoding per value |
| no byte after a Brotli stream, no large-window Brotli | the blob is exactly one RFC 7932 stream |
| every byte of a coder stream read | bytes no decoder reads are not the encoder's |
| mode at most 0o7777, attributes below 2^32 (draft: masked, cut) | refused instead of changed silently |
| svarint, xxh3, BLAKE3, the modification time and the token table defined exactly; the model table with SHA-256 of the token table | a second implementation needs nothing but this document and the model files |
| limits listed as the limits of version 1; memory only for bytes present | a reader accepts all of them and nothing beyond |
| extraction: no link through a link (all versions) | `d/up -> ..` with `esc -> d/up/..` escaped the destination |
| the promise covers decoding; re-encoding is a regression test | the encoder's bytes depend on library versions and on writer policy |

### Draft 0 revision 2 and 3 (2026-12)

Revision 1 was the header-only draft of the prototype phase (`tn-model/src/format.rs`). Revision 2 is the first
complete container. Revision 1 files were never written.

| change | reason |
| --- | --- |
| ORIGINAL (size + BLAKE3) moved from the header to the end record | lets the writer stream: the checksum is known only after the input has been read |
| end record is a TLV section list with a fixed 8-byte tail (`back`, `"1CNT"`) and a TOTALS section | extensible; found from the end of a seekable file; proves the file is complete |
| STREAMS section replaced by LAYOUT (block size, max streams, max tokens per stream, all upper bounds) | the stream count is per block; the bounds let a decoder allocate before reading blocks |
| WINDOW section replaced by CONTEXT, which adds the attention variant (8 / 16) | the variant changes the model output |
| ENSEMBLE section replaced by PREDICTOR; only key `adaptive_head_shift` | the predictor is the LLM alone; n-gram, mixer and confidence skip were dropped after the ablation |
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

## Appendix A. Draft only (format version 0)

Format version 0 is the draft of release 0.1.0-preview.1. This release still writes it when a setting outside the
frozen subset is used (`tn compress --att16` or `--adaptive-head`), and still reads the draft files of
0.1.0-preview.1. **There is no compatibility promise**: a later release may stop reading or writing them.

The layout is that of sections 1 to 5, with these differences:

- FORMAT_VERSION 0, NUMERICS `numerics-1-draft` (no other numerics name). In this release it is computed by the
  same code as `numerics-1`, with the window, sinks and attention variant of the CONTEXT section.
- CONTEXT: window 2 to 2048, sinks below the window; attention variant 8 or 16. Variant 16 = int16 Q/K/V with 15-bit
  probabilities.
- PREDICTOR: the key `adaptive_head_shift`, value k in 1..=24 (svarint): an adaptive head with learning rate
  2^-k (docs/NUMERICS.md, appendix A). Absent = off. Any other key is refused; if a key appears twice, the first is used.
- Block size up to 2^30.
- Read with the rules of 0.1.0-preview.1: non-minimal varints, reserved flag bits, an explicit CONTENT = 0, bytes after
  a Brotli stream and large-window Brotli streams are accepted; modes are masked to 0o7777 and attributes cut to 32
  bits; unread bytes at the end of a coder stream are not checked.
- The rules that apply to every version: a window above 2048 is refused; the extraction rules of section 5 (including
  rule 3 (d)); memory only for bytes present.
