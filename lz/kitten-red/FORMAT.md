# Kitten Red format descriptions

All multi-byte values are little-endian.

## File format

A Kitten Red file (`.kit`) consists of a 24-byte header followed by the bytestream (the following offset and size
values are decimal):

| Offset | Size | Description |
| ------ | ---- | ----------- |
| 0      | 9    | Signature: `kitten` followed by `FF 00 00` (red in R, G, B order), i.e. `6B 69 74 74 65 6E FF 00 00` |
| 9      | 2    | Bytestream version (currently 0) |
| 11     | 5    | Reserved: written as zeros, ignored when reading |
| 16     | 8    | Decompressed data size in bytes |
| 24     | -    | Bytestream (the rest of the file) |

Files with a different signature or bytestream version are rejected. A file with empty data consists of
the header only.

## Bytestream format

Kitten Red bytestream is a series of compressed sequences and/or uncompressed data blocks.

The bytestream doesn't store its own size or the size of the decompressed data: the decompressor must know
both (the file format stores the decompressed data size in the header). Decompression succeeds only if
the whole bytestream is consumed and exactly the expected number of bytes is produced.

The first byte of the next element determines its type: `00` starts an uncompressed data block, any other
value starts a sequence (it's the first token of its token block).

### Uncompressed data block

```
[Marker (00), 1 byte]
[Block length (N), 4 bytes]
[Data, N bytes]
```

The data is copied to the output as is. The compressor uses uncompressed blocks for data that it can't
compress well enough (see `minUncompressedBlockSize` and `uncompressedBlockMargin` in
`KittenRed/compressor.h`).

### Sequence

It looks like this:

```
[Token block, 256 bytes]
[Extra match length bytes]
[Processed offset bytes]
[Literal bytes]
```

Token block contains 256 8-bit tokens. Every byte has this bitfield layout:
- bits 7:6 - token type;
- bits 5:4 - low processed offset bits;
- bits 3:0 - encoded data slice length.

Token types:
- 0 - literal run: copy the next bytes from the literal bytes;
- 1, 2, 3 - match: copy bytes from the already decompressed data. The type is also the number of
processed offset bytes of the match (1-3).

For a literal run, bits 5:0 contain its length (0-63). A literal run with length 0 doesn't produce any output.
Such tokens pad the last token block of the bytestream to 256 tokens. The first token of a sequence must not
be `00`, because it would be read as an uncompressed data block marker.

For a match, bits 3:0 contain the encoded match length (L):
- L = 0-14: the match length is L + 4 (4-18);
- L = 15: the match has an extra match length byte (E, 0-236), and the match length is E + 19 (19-255).

Extra match length bytes are stored one per match with L = 15, in token order.

Encoded offset bytes are stored per match, in token order: 1, 2 or 3 bytes depending on the token type.
They form a little-endian processed offset. Together with the low processed offset bits (bits 5:4 of the token)
they give the encoded offset and the match distance (the final match offset):

```
encodedOffset = (processedOffset << 2) | lowProcessedOffsetBits
distance = encodedOffset + matchLength
```

The match copies `matchLength` bytes starting `distance` bytes before the current output position.
The distance must not exceed the number of bytes decompressed so far. Because the distance is always at least
the match length, a match never overlaps the data it produces, so it can be copied with a plain
memory copy.

Processed offset ranges by token type:

| Token type | Encoded offset bytes | Processed offset |
| ---------- | -------------------- | ---------------- |
| 1          | 1                    | 0-1023           |
| 2          | 2                    | 0-262143         |
| 3          | 3                    | 0-67108863       |

Currently, the reference compressor limits match distances to 16777215 bytes.

Literal bytes are the contents of all literal runs of the sequence, stored in token order. The next sequence or
uncompressed data block starts right after them.
