# Guarded single-GPU execution on Linux

Use `scripts/operations/guarded_run.py` as the foreground command of a dedicated systemd user scope. This is an opt-in launcher for long physical qualification jobs. It does not change MagicQuant's normal command defaults or model construction identity.

Set `MemoryHigh`, `MemoryMax`, `MemorySwapMax=0` and any desired CPU quota and weight on the scope. Pass matching `--expected-high-gib` and `--expected-max-gib` to the launcher. It verifies the actual cgroup files and refuses to start if the scope is missing, already contains another process, or is configured differently. Check parent cgroup constraints independently before selecting ceilings. Set the target PCI address and ROCm UUID together. The launcher validates the PCI identity and masks the child to that one device by default. For a temporarily authorized multi-GPU job, repeat `--extra-gpu PCI UUID ADMIT_MIB RESERVE_MIB`. Each device has independent admission and emergency limits, and visible device order follows the arguments. This controls visibility and safety headroom. Specify tensor placement separately on the worker command.

Supply the admission and runtime RAM and VRAM floors separately, and repeat `--disk PATH GIB` for every required filesystem. Base the admission budget on the observed startup and steady-state working set above the desired runtime reserve. Scope ceilings are allocation limits rather than memory reservations. Repeat `--device` for diskstats devices to capture. Supply a fresh `--events` path and an explicit `--seconds` duration. Zero disables the elapsed-runtime ceiling.

Admission observes for at least 300 seconds. It requires 60 continuous qualifying seconds with global full memory PSI avg10 below 1%, global full I/O PSI avg10 below 2%, and all admission resource floors met. The sampled swap-out rate must stay at or below 0.5 MiB/s and the rolling 60-second delta at or below 8 MiB. Sampling gaps longer than three seconds reset the quiet streak. The guard can wait up to 900 seconds total if a sample in the previous minute had all resource floors, global full memory below 2%, global full I/O below 5%, and swap-out below 5 MiB/s. It stops early if that near-qualification evidence disappears. Scope swap, hard-limit events, and OOM events refuse admission. These are workload policy thresholds, calibrated against retained runs and independent of the runtime emergency thresholds.

During execution, hard RAM, VRAM, and disk floors, cgroup hard-limit/OOM events, 10% global full memory PSI, 30% global full I/O PSI, and 100 MiB/s severe swap-out retain priority. `--swap-recovery` permits the existing single bounded pause for severe swap-out while continuing to check emergencies and requiring quiet swap-in and swap-out before resuming. Moderate pressure must persist beyond its grace and duration window. `--monitor-moderate-io --progress-log PATH` monitors paced read byte counts, collector chunk completion, and normal perplexity chunk markers. It permits moderate global I/O only while scope I/O, global memory and swap remain quiet and the worker is progressing. It stops a worker after 150 seconds without verified progress outside an authorized pause.

`--pressure-retries` selects an initial allowance of zero through three pauses for sustained moderate global pressure. Resuming requires five quiet seconds including low swap-out. The memory backoff starts at 45 seconds, and `--io-backoff-seconds` selects the I/O backoff. The guard grants one 60-second extension when normalized pressure has at least halved and swap-out remains below 5 MiB/s. After the initial allowance, fresh progress and at least 60 seconds since resumption can earn another pause. The guard caps this policy at six moderate pauses and 600 accumulated paused seconds. The separate severe swap policy retains its independent deadline. A paused worker can still hold charged RAM and VRAM. Pause, resume, and shutdown signals go to the workers in the dedicated scope, including workers that create their own process groups. The guard verifies scope membership after opening a PID file descriptor and escalates on shutdown timeout. Run it as the foreground command of the scope, with the outer launcher outside the scope. The launcher never restarts a child by itself. A campaign runner may start a later worker only after reconciling terminal state and independently validating the identity and coverage of its checkpoint.

For the kernel definitions of stall time and scope counters, see [Linux PSI](https://docs.kernel.org/accounting/psi.html) and [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html).

Telemetry records host and scope PSI, available RAM and VRAM, both swap counters, scope memory and CPU counters, and selected device counters. PSI is a stall signal. Neither a low PSI sample nor a healthy host memory reserve proves application responsiveness. For shared hosts, pair the run with a lightweight out-of-scope scheduling-latency sample and retain direct reports of foreground impact if available.

## Opt-in direct model read pacing

When a Linux scope lacks an enforceable `io.max`, the optional `scripts/operations/paced_model_read.c` interposer can pace the pinned llama.cpp direct loader. Compile it with `cc -O2 -shared -fPIC paced_model_read.c -o paced-model-read.so -ldl -pthread`. Set `LD_PRELOAD`, `MQ_PACED_READ_FILE` and `MQ_PACED_READ_MIB` on the worker command alone. Use a file on a filesystem that supports `O_DIRECT` and opt in to `--load-mode dio`. Confirm that the worker logs verified `O_DIRECT` and record elapsed byte counters. The shim matches one file inode, bounds direct reads, and rejects an observed buffered fallback. It is not a general filesystem or GPU memory limiter. GGUF metadata, demand faults in the separate lazy Engram mapping, and other processes are outside its cap.

For Qwen4, the verified probe used `--no-host` and `GGML_CUDA_NO_PINNED=1` to avoid optional pinned buffers. It independently checked the actual CPU, GPU and mapped Engram allocations. Keep guards enabled during allocation and loading. Treat a changed offload or buffer-placement route as a distinct calibration cohort until numerical equivalence has been shown.

## Opt-in standalone graph write pacing

Set `MAGICQUANT_RECIPE_WRITE_MIB_PER_SECOND` on the worker command
to pace logical tensor writes during standalone graph assembly. The
setting takes a positive integer in MiB/s. The writer uses bounded
chunks and preserves the ordinary file layout and payload bytes.
It leaves operating-system writeback, model reads, and verification
reads under the existing guards. Use the same pressure limits and
verify output hashes. The default writer does not apply pacing.

For a standalone benchmark cohort on a compatible Linux llama.cpp build,
set both `hardware.benchmark_paced_read_library` to the absolute path of
the checked interposer and `hardware.benchmark_paced_read_mib` to a
read cap from 1 to 512 MiB/s. The native child uses direct I/O and pageable host
weights. MagicQuant requires the interposer's verified O_DIRECT marker on
successful runs. The pacing library content digest and rate participate in
the hardware-plan and measurement identities. Generate references under
that same cohort before evaluating candidates. Leave both fields unset to
use the ordinary loader. To opt in to paced selected tensor graph
scoring, additionally specify `hardware.benchmark_selected_paced_read_library`
with the multi-file interposer and pin the GPU. Supply independently
qualified selected and standalone route evidence. Optionally set
`hardware.benchmark_selected_paced_read_mib` from 1 to 512 MiB/s to
change the selected donor read cap independently. It inherits the
standalone cap when omitted. Changing only this setting changes the
selected route identity and requires new selected-route qualification.
MagicQuant checks the
selected pacing library and command identity and the matching ordinary
settings before selecting the graph route. Without an eligible witness
or class, it falls back to ordinary construction.

When a paced native reference run is interrupted between domains, restart
with the same configuration. A completed domain can resume from its
per-domain receipt when its reference definition, logits and log digests,
GPU slot and offload depth still match. Missing or modified outputs require
a fresh measurement. The combined benchmark manifest remains contingent on
all requested domains completing.

### Paced reference verification

With Linux benchmark pacing configured, MagicQuant checksums reference logits
of at least 1 GiB through direct reads at the configured cap or 32 MiB/s,
whichever is lower. A lower rehearsal hash cap still applies. Standalone and
selected benchmarks share this verification path. It checks the complete
length and digest and revalidates the file identity, so the read mode does
not change the numerical cohort. This requires direct-read support on the
filesystem that holds the logits. A failed direct read surfaces as an
evidence error. Ordinary unpaced configurations continue to use buffered
reads.

For repeated Linux runs against trusted local reference files, opt in
with `hardware.retain_benchmark_reference_digests: true`. The first
use hashes the full reference and persists a small adjacent digest
receipt. A restart reuses the digest only while the local device,
inode, size, modification time and change time still match. An edit
or replacement requires hashing the file again. Reference provenance,
expected digest comparison and position checks still run. Use this
option with a reference directory that the campaign controls. The
option defaults off.

Set `hardware.uncap_benchmark_reference_hash_reads: true` to hash large benchmark reference files through direct reads without a rate limit. The digest and file-identity checks still apply. This setting defaults to false.
