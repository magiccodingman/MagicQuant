# Qwen4 expert pack qualification

MQ-021 begins at `facd5633c6ecd75f895430e96236cab966efd38e`.
The authoritative revised BF16 GGUF SHA-256 is
`6e5a3a7fe8900b49380ae36909ce78b926aa0a3b74d320f2504f591949b97d7e`.
The imatrix SHA-256 is
`387d6136368570484c209d5eab79d34b852867e7e4eb3c60e96a1a5d3a346cda`.

An indexed inventory and matrix alignment audit of 912 source tensors
found 123 rank-three expert operands. All have BF16 payloads and
Q6_K-aligned row widths. The recorded counts have physical shape
`[1,256]`. Of these tensors, 114 have counts for all experts, six
in blocks 10 and 11 have one zero-count expert, and three in block
40 lack imatrix entries. These groups require distinct evidence.

The native quantizer uses one row of normalized weights per expert.
A zero-count expert in an otherwise present entry uses unit weights.
An absent entry uses a null weight pointer for formats that allow
encoding without imatrix. The rank-three pack encoder streamed
one expert at a time and reproduced Q8_0 and Q6_K payloads from
independent one-tensor native controls for both block-10 and block-40
gate tensors. Q8_0 payloads were 285,212,672 bytes and Q6_K payloads
220,200,960 bytes for each `[2048,512,256]` operand.
A two-tensor LFM3 Q6_K fixture retained the exact serialized pack
SHA-256 `f0caffdd69d54126a4f867616b712d762b83a02f00a5f2df3712d79b361025f8`.

The manually selected format and operator allowlist bounds the pack
witness. Production graph resolution still needs architecture-specific
construction admission, verified exact recipe composition against
authoritative BF16, protected component handling, and paired live
evaluation and native finalist evidence. The existing LFM3 class
does not establish these Qwen4 properties. MQ-014 remains paused.

## Metadata parser qualification

The opt-in tokenizer directory reader preserved complete metadata JSON and
the original digest for both LFM3 and revised Qwen4 using installed and
runtime-pinned gguf-py. Read duration in the ordered installed-reader
comparison changed from 10.79 s to 4.15 s for LFM3 and from
13.84 s to 4.83 s for Qwen4. The pinned comparison changed from 10.72 s
to 4.27 s and 13.36 s to 5.27 s respectively. These are isolated reader
observations on a shared machine, not pipeline speedup estimates.

Both readers agreed on small little- and big-endian fixtures and rejected
a malformed tokenizer extent and a truncated header. The accelerated
reader also rejected a sparse reference fixture whose live stat identity
changed during the read. It leaves payload verification and protected
tensor selection intact.
