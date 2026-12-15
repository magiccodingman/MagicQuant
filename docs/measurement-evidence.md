# Measurement evidence and timing

Benchmark reuse now requires a versioned content envelope in `bench_metrics.json`.
The SQLite `AiBenchmarks.EvidenceIdentityHash` points to that envelope. A DB tuple,
plausible scalar values, equal GGUF byte length, or an old raw log is insufficient.
This is a change to what counts as current measured evidence, so old untagged runs
must be measured again before they can drive current selection or prediction.

## What is identified

The envelope records the SHA-256 of the native GGUF and the measured output GGUF.
Recipe identity includes the base quantizer argument, group overrides, actual
group rules and fallback rules, relevant learned tensor-map contents, active
imatrix bytes and whether that imatrix is applied, the quantizer and adjacent
llama/ggml libraries, an explicit quantization-recipe contract version, and CPU/writer
policy inputs. Native GGUF contents cover the tokenizer and converted model
metadata actually supplied to the quantizer.

The quantization contract version must be bumped when tensor resolution,
materialization or quantizer arguments change. Whole-assembly IDs are deliberately
excluded so predictor, CLI and documentation-only changes can compare existing
measurements without repeating inference.

Evaluation identity includes the perplexity executable and adjacent libraries,
hardware and execution-plan policy, requested character-based corpus budget,
context/command policy, actual corpus bytes, and the native reference-logit
content and producer definition for each domain. The result records whether
independent GPU topology was permitted. Existing native-process logs retain the
actual command and topology details. Native reference generation still stores
native KLD as zero; this is not a measured comparator self-comparison.
Artifact comparisons with an explicit reference require KLD even when their
carrier ID is BF16/F16/native. Such comparisons retain measured self-comparison
values rather than replacing them with the native-reference zero convention.

The default target named `tokenTarget` remains a **character-based approximation**:
the corpus builder requests at least four characters per requested token and may
overshoot by a source row. These changes do not introduce exact token chunks,
multi-fidelity promotion, confidence intervals, or cross-topology numerical
equivalence. Hardware/plan identity prevents reuse across changed recorded
policies; it does not establish that two allowed slots produce identical logits.

File contents are hashed in full once per observed path/length/write-time/creation-
time tuple in a process. This amortizes reads of large GGUFs and logits. Treat
campaign inputs as immutable: replacing contents while deliberately preserving
all file metadata is outside this cache contract. File stamps are checked after
hashing, and measurement inputs are revalidated before results are saved. Drivers
and externally loaded libraries outside the llama binary directory are not fully
captured by this first implementation.

The Phase 4 execution-plan fingerprint excludes probe durations and summary
throughputs. These remain available in the hardware probe cache and native logs.
The fingerprint includes the ordered slots and their device lists, established
offload limits, split and memory policy, and independent-topology crossover.
A timing change that moves that crossover changes the dispatch policy and its
identity. Previous live fingerprints require a fresh comparison under the new
policy. Recorded historical reads still use their original fingerprint and raw
logs, and the quantization recipe contract does not change.

## Cache and historical behavior

- Same source, recipe, artifact, evaluation and reference may reuse a completed
  result, including after a temporary candidate GGUF has been cleaned up. If the
  candidate GGUF is present, its content digest must match.
- Missing or mismatched envelopes, changed imatrices, changed corpora, changed
  budgets, changed evaluators and changed materialized outputs are cache misses.
  Raw per-domain logs are never promoted into current metrics by themselves.
- Native reference logits have a producer/content sidecar. The existing native
  benchmark hydration path regenerates references when that proof is absent or
  incompatible. Candidate comparison refuses unproven references.
- Forced baseline relearning now forces measurement after rebuilding. Inner disk
  or log reuse cannot override that request.
- Snapshot retrieval requires exact active imatrix identity, including explicit
  imatrix-off. A configured but unrecorded active imatrix yields no snapshot.
  Snapshot domains are exact; Code/Math cannot stand in for General.
- Evidence reads validate current source, recipe, corpus, references and toolchain.
  Once the live execution plan is available, the archive and training snapshot
  readers use its numerical routing identity. Offline tools can read the recorded
  context without rediscovering GPU scheduling. An explicit known imatrix hash can select a recorded
  bucket without the original calibration file inside the diagnostic read scope;
  live search also checks the active imatrix application policy, and new execution
  still needs bytes. The diagnostic scope never relaxes new-run cache matching.
- Existing metrics and raw logs are copied into a per-benchmark `history` folder
  before a fresh evaluation replaces them. A DB row whose identity is replaced
  is also archived under `Benchmarks/_evidence_history/database`. Archives are
  historical evidence, not an automatic input to current training.
- Native artifact repair preserves compact evidence and prior history outside the
  directory being cleared, under `_evidence_history/native-repair`, while allowing
  the large serialized logits to be regenerated.
- Prepared external baseline tensor maps are persisted against an unmeasured
  identity placeholder before their first measurement. That placeholder has no
  current evidence or categories, so learning the recipe does not invent a score.
- Isolation deduplication now verifies full concrete tensor overrides and base
  quantizer argument equality, requires current source evidence, and records the
  source evidence hash in the derived envelope.

The nullable DB column does not create a complete immutable multi-evaluation
relational history. SQLite still stores the current measurement for its existing
logical tuple; historical envelopes and DB snapshots live in the archive. This
is deliberate groundwork for a richer evaluation-definition schema.

## Frozen text for separate evaluations

`BenchmarkService.RunAllBenchmarksAsync` accepts an optional
`IReadOnlyDictionary<string, string> corpusOverrides` with domain keys `general`,
`code`, and `math`. The service reads supplied local files directly, hashes their
actual bytes, and leaves the default corpus files unchanged. It does not trim,
tokenize, shuffle, or expand a frozen file to satisfy `tokenTarget`.

Generate native references with the same frozen files before comparing
candidates. Use separate benchmark and reference directories for discovery and
validation campaigns; reusing a reference path for different text invalidates
the old reference identity. An explicit text override does not by itself enforce
a train/holdout split. The caller must provide disjoint frozen data and preserve
the split in its experiment manifest.

## Timing groundwork

Concurrency limits and scratch root ownership are unchanged. Small JSON sidecars
next to quantization logs record scratch queue wait, CPU queue wait, quantization
with preparation, and benchmark time with identity/persistence overhead. The
benchmark envelope records GPU queue wait and elapsed perplexity-process totals.
Scratch sidecars record artifact lifetime and cleanup time. Native-process totals
include model loading, inference and any retries; they are not pure kernel time.
`QuantizationRun.DurationMs` keeps its existing end-to-end meaning.

These measurements support a later controlled experiment separating scratch
writer ownership from artifact lifetime. No throughput gain, overlapping queue,
tensor-payload cache or hot-swapping implementation is claimed by this change.

## Validation boundary

`BenchmarkEvidenceTests` uses temporary files and SQLite fixtures to exercise
warm reuse, content changes, reference compatibility, legacy rejection, exact
imatrix snapshots, scalar validation, historical preservation and recipe
equivalence. It performs no model inference. Before adopting new performance or
numerical policies, run a small-model A-to-B imatrix warm-resume comparison,
native self-comparison, paired topology check, forced-relearn run, and frozen
discovery/holdout campaign with actual native processes and hardware.

## Comparing independently qualified components

Record the named reference with every KLD result. Absolute KLD uses the original native BF16 model. A component-local comparison uses the same trunk with the authoritative BF16 component. A normalized trunk comparison uses a high-precision trunk containing the selected component. A contextual isolation result belongs to the exact measured carrier and changed group. These answer different questions. A difference between two absolute KLD values is not a direct component-local measurement.

Qualified-component receipts scope physical payload identity separately from the derived resource objective. Resource-excluded byte counts need verified component payloads. Retained frontiers also require compatible evaluator, corpus, reference and actual offload route. Measurements made with variable components stay in their original historical cohort until compatible construction and evaluation have been established. [Methodology](../wiki/qualified-components.md).

A new normalized donor measurement binds the exact donor map and selected component to the construction-policy digest. The policy covers the authoritative source, applying the active imatrix, quantizer identity, source freezing, and the carrier's construction settings. Older receipts can still be read using their historical identity. Their older recipe hash cannot satisfy the new measurement identity for cache reuse.

When a benchmark is archived, MagicQuant retains the source-preservation resource receipt alongside its numerical metrics if the receipt matches that exact measurement and artifact. A receipt from a different result stays out of that historical entry.
