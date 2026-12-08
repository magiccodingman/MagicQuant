# Qwen4 native BF16 imatrix checkpoints

## Question and scope

Can a single accelerator keep native BF16 Qwen4 loaded while publishing recoverable calibration progress? The authoritative BF16 trunk and lazy BF16 Engram were held fixed. The tested component placement and operating limits carry forward from the [paced single-GPU record](qwen4-paced-single-gpu.md). Both the 819-chunk paced and the independent 898-chunk historical checkpoints were preserved. Private trial coverage is separate from production coverage.

## Physical qualification

MQ-002 used an isolated collector built from [llama.cpp 59b7165](https://github.com/ggml-org/llama.cpp/commit/59b716523f1ba73be12a9f0f51eb4c072b7fa523), with its [exact experimental source delta](evidence/qwen4-mq002-collector.patch). Stock periodic writes can run from collection callbacks before every tensor has accumulated observations for the chunk. The isolated experiment wrote after the completed decode and perplexity work, synchronized the backend, then reused the GGUF serializer with a file sync, atomic rename and directory sync.

| Route | Input and output | Median chunk interval | Time to collection | Guarded wall time |
| --- | --- | ---: | ---: | ---: |
| One persistent load | 819 → 835 | 10.01 s | 804.79 s | 978.08 s |
| Fresh load from durable snapshot | 827 → 835 | 10.52 s | 924.60 s | 1051.26 s |

The first process saved at 823, 827, 831 and 835, with write latencies of 1.07–1.32 s. The second saved at 831 and 835. The endpoints had identical types, shapes and values in all 2,532 named arrays, including all 31,233 dense and expert counts and both sets of 48,635,904 activation-statistic values. The restarted metadata contained an additional occurrence of the same corpus path. Both runs used GPU 1, 18 of 42 offloaded layers, 512 context, batch 256, microbatch 128, four threads, flash attention off, no optional pinned host buffers, direct host weight reads with adaptive pacing up to 96 MiB/s and a 39,063.38 MiB lazy Engram buffer. Peak scope memory was 43.37 GiB on the uninterrupted run and 42.44 GiB on restart. The guard paused and recovered from I/O pressure. Neither scope reported a memory-limit or OOM event.

- Authoritative GGUF SHA-256 `c5848226a9b7d30f2c487f1df6164f9fd3adc25299db286d5c25db1db7a9083a`.
- Ordered corpus SHA-256 `3986e973894fe0a3ee2a4d0d3b511468a965912b067563f866666f41470334c8`.
- Experimental collector SHA-256 `2eedd65c0bcf9d066e29b802736134c51109e59f6c180b95402ca1aaf631780c`.
- Beginning 819-chunk matrix SHA-256 `8f3813ba5089e8b08152d263f0d5219325f15858138fad831edf149a7a742de6`.
- Restarted 827-chunk snapshot SHA-256 `34e5978fd3ea599e2539926281e7b2b65a5ec4c5205be181c35e5efa6abb916b`.
- Continuous 835 result, byte-identical to its 835 snapshot, SHA-256 `e24825a180ff74d7cf3c6ae6f649a4eefe9afd29406b8c497f3843634a85ad74`.
- Restarted 835 result SHA-256 `5b2fb6e64d8a7f919f4d0572ceac867cc289f256e42a91ffb66d4db4033f75df`.

## Reusable integration

The [native manifest](../../src/MagicQuant/NativeRuntime/manifest.json) pins upstream and identifies the [managed patch](../../src/MagicQuant/NativeRuntime/imatrix-durable.patch). Managed builds retain the complete-group trigger and add file publication checks, identity metadata, dataset metadata deduplication, a recovery path for the final chunk, and bounded checkpoint retention. If an interval falls inside a multi-sequence batch, the snapshot is taken at the next completed batch. The managed path retains two snapshots while collecting, then removes them after durable final publication. Resume requires a fixed GPU layer count and auto-fit disabled. Numerics and loader settings retain their stock defaults unless separately configured. Physical Qwen4 runs in this record used the isolated trial binary. The managed implementation is qualified separately by CPU fixtures.

The installer builds each revision and mode in a separate generation and records the source, patch digest, CMake arguments, toolchain and binary digests. Vanilla installs use upstream source without any MagicQuant patch. The stable pin advances only after the patch applies to the proposed source, the native tools compile, and the checkpoint CPU qualification passes. Requalify runtime- and architecture-specific numerical compatibility before using a different build with historical statistics.

The [CPU fixture](../../scripts/test_native_imatrix_checkpoint.py) uses the upstream stories260K-f32 model, a generated text corpus, CPU-only execution, 64-token context and a pinned model digest in CI. It checks timeout-free complete-chunk progress, atomic interruption during file sync, exact matched restart, dataset deduplication, one-chunk and completed-corpus recovery, multi-sequence boundaries, retention and the ordinary collector path.

The experiments support avoiding unnecessary model reloads when the resource envelope stays stable. They leave complete production calibration, compatible reference scoring, normalized physical baselines and the ordinary production rehearsal as separate gates.

A separate CPU integration smoke used the application imatrix service with a generated JSONL corpus and a receipt for the isolated managed test binary. It cancelled after a published 14-chunk snapshot, resumed to 1,532 chunks, and matched every tensor array against uninterrupted collection. The service published the canonical result and success receipt, reclaimed completed snapshots and reused the canonical result on the following request. A local Git/CMake fixture exercised explicit latest-vanilla installation, reuse and a side-by-side update while retaining the old generation. That fixture tests installer behavior without depending on moving upstream HEAD.

## MQ-003 sustained GPU 1 result

One guarded 18-layer BF16 load continued the uninterrupted private 835-chunk checkpoint toward 1,091. The guard exited on the host-RAM reserve after 1,797.09 seconds of supervised work. It had paused for sustained global memory pressure 24 seconds earlier. The final sample reported 32,719 MiB available against a 32,768 MiB reserve, 3,766 MiB free VRAM, no scope swap, and no scope hard limit, throttle or OOM event. Two kernel memcg OOM events during the overall window identified other scopes. Global conditions cannot be assigned to one process from the available telemetry.

The run completed **92 new chunks**, producing **23 validated atomic snapshots** through **927/2,936**. The latest SHA-256 is `cafb26b475cd99b457e9233b96a71c69cfa8fd1c33c2470ada1ae8276e0d1061`. Each snapshot matched the seed inventory, retained 512-token chunks, had finite activation sums, and advanced 513 dense counters by 2,048 while preserving monotonic expert counts. The supervised window used one load. No retry or promotion followed the guard exit.

Time to first collection was 845.32 seconds and the first pass took 12.69 seconds. The sustained interval was 9.70 seconds median, 8.41–16.50 seconds range, and checkpoint writes took 1.04–2.31 seconds. Scope anonymous memory was about 40.87 GiB at the first chunk and at termination. Scope memory peaked at 44.20 GiB, while global available RAM fell from 44,188 MiB near the first chunk to 32,719 MiB at the stop. The measured route demonstrates that durable progress survives an interrupted session. It leaves completion of the full calibration under realistic host pressure unverified.

The [compact receipt](evidence/qwen4-mq003-sustained.json) includes every snapshot digest, timing and resource observations. The original 819 and 898 checkpoints and the private 835 seed were all rehashed after the trial. The final 927 snapshot belongs to the isolated experimental lineage. The managed installer uses a new collector and identity metadata, and cannot automatically import that lineage. Continue using the same isolated qualification route, or explicitly validate a migration, only after owner authorization.

## Final BF16 readiness continuation

The publication policy preserves the exact authoritative BF16 Engram. Compressed Engram qualification is optional and is outside the launch gates. The retained GPU 1 lineage reached 1,455 in MQ-008, 1,967 in MQ-009, and 2,319 in MQ-010. The latter stopped after its existing three I/O recovery pauses were consumed. The 16-chunk save cadence remains active throughout this lineage.

The next GPU 1 run rehashed its 2,319 seed and advanced to **2,447/2,936**, with all eight snapshots passing the unchanged inventory, 512-token chunk size, finite activation sums, monotonic counters and expected 8,192 increments on the 513 advancing dense counters. The authoritative continuation digest is `1bd7ca6520a07bc8a651b297333af854c876414b2bb57ed9e2e8ed0820b2e1f3`. The prior 2,319 seed remains intact. The native process reached chunk 2,462 in memory, which was beyond the last durable save. No complete matrix was emitted.

The isolated collector retained its known 18/42-layer GPU 1 route and digest `28bd50c9a3ef7fef98a6f548ff061e97beb94c4616641dcf5f1816692c82aed5`. It took 723.91 seconds to begin collection and its median chunk interval was 9.35 seconds. The 111.86 MiB/s global swap-out trigger paused at chunk 2,431 and recovered after 22.92 seconds. A second global burst of 191.37 MiB/s stopped the run at 2,110.53 supervised seconds. Scope swap and scope high, max and OOM events stayed at zero. The counters do not identify the workload that caused the global bursts.

A separate 128-chunk qualification window raised admission to 73 GiB available RAM and required zero active swap-out. Its 301-sample passive baseline ended with zero memory and I/O full PSI and no swap-out, but the final 60 samples each fell below the RAM gate (74,194–74,538 MiB versus 74,752 MiB). It refused before loading. The GPU and workload scope are released and no retry is scheduled. Neither run changed the runtime, resource guards or production configuration.

Keep the 2,447 snapshot as the continuation point, with 489 chunks still required. Proceed when the stricter quiet admission envelope holds. The remaining work is the complete native matrix, matched native reference and normalized baseline scoring, then bounded ordinary discovery, export/clone and restart qualification. The experimental collector and its proven lineage remain separate from the managed-runtime migration gate. Passing CPU or CI checks does not satisfy these physical gates.

The shorter segment then returned to the previously qualified 60 GiB RAM admission threshold while keeping zero active swap-out for the final quiet window. It loaded once and advanced from 2,447 to **2,559/2,936**, with seven validated snapshots. The latest digest is `1a003c0a848dd8a546c8ce8c04f60e03dcc7075c7b32d86732e042969e811ca4`. The collector reached 2,562 in memory. Its 8.88-second median chunk interval ended in a global I/O pause. After 150.73 seconds paused, global full I/O was still 14.83% and scope full I/O was 0.00%, so the unmodified guard terminated. The host still reported above 13% current full I/O at follow-up. This leaves **377 chunks** and an unavailable quiet admission window. Retain the verified checkpoint and unchanged guard policy. A strict reference configuration check passed without initializing the runtime, and the physical reference remained gated.

## Completed authoritative BF16 matrix

MQ-012 continued the verified 2,559-chunk matrix on physical GPU 1 and published a verified 2,815-chunk checkpoint with SHA-256 `2097a6a0c151ee89053f9ef09f9cff0031669d71176eb09b87ea555dc3fe4e9a`. Its global swap-out stop followed six additional chunks that were outside the last durable save. No scope swap or memory-high event occurred. A first admission with 88/96 GiB scope limits refused before loading when the final quiet streak lasted 48 of the required 60 seconds.

MQ-013 passed admission under the 88/96 GiB scope limits and zero scope swap. It collected chunks 2,816 through 2,936 in order in one load. The collector closed its final output before a severe global swap-out stop during teardown. Offline validation checked the final GGUF's complete 2,936 × 512 coverage, exact inventory of 2,532 tensors, finite statistics, monotonic counts, and expected increments across 513 dense counters. It verified seven 16-chunk intervals and one final nine-chunk interval, then promoted and independently rehashed the saved artifact. The 389,439,744-byte matrix SHA-256 is `387d6136368570484c209d5eab79d34b852867e7e4eb3c60e96a1a5d3a346cda`.

The ordered exported corpus digest is `3986e973894fe0a3ee2a4d0d3b511468a965912b067563f866666f41470334c8`. The authoritative source and isolated collector identities remained unchanged. The observed route used 18/42 offloaded layers, context 512, batch 256, microbatch 128, four CPU threads, flash attention off, lazy BF16 Engram reads, and verified paced direct I/O. The median inter-chunk interval was 8.80 seconds. Peak scope memory was 45.92 GiB, with zero high-limit events. It stayed below the previous 48 GiB high limit, so this run does not isolate the effect of increasing the scope limits. A later managed-runtime invocation must retain this artifact's actual collector lineage. Validating the completed matrix does not establish that isolated intermediate snapshots can resume under the managed collector.
