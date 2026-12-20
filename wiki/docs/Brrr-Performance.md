# Brrr: measuring discovery performance

MagicQuant does two kinds of expensive work: prepare candidate models and evaluate them. Brrr is the performance accounting method used to see how efficiently those two activities fit together.

## The snowball effect

A new model starts with its authoritative source and an empty generated-encoding inventory. The first candidate may require a great deal of encoding. Later candidates can reuse the resulting tensors, and new combinations may need no new encoding at all.

A warm inventory is not the same as a warm benchmark cache. A new recipe can have every tensor ready but still require inference to measure its quality.

## Read the measurements together

| Measurement | What it answers |
| --- | --- |
| Request-time tensor and byte readiness | How much of the requested model already exists when the request arrives? |
| New unique encoded bytes and reuse hits | How much construction work is actually new? |
| Preparation latency | How long before a candidate can enter the evaluator queue? |
| Fresh results per active hour | How quickly are we collecting new benchmark evidence? |
| Evaluator lease occupancy and ready-queue wait | Is the evaluator supplied with work, or is preparation the bottleneck? |
| Useful execution time | How much time is spent performing useful inference, where directly measured? |
| Inventory growth and scratch reclamation | How much unique data remains, and how much temporary data was released? |

Readiness by tensor count and by bytes can tell different stories: one very large missing tensor can dominate preparation despite a high count-based hit rate.

Lease occupancy is not GPU utilization. A process can hold a lease while loading weights or doing CPU work. With multiple evaluator slots, aggregate slot-seconds and elapsed wall seconds are different denominators.

## An example from the research

In a matched warm LFM3 32-map batch, one evaluator slot completed the batch in 156.14 seconds, while three slots took 80.42 seconds. Both observed 4,896 encoding hits and no misses; throughput rose from 737.81 to 1,432.46 fresh evaluations per hour with matching numerical traces. This is the benefit of ready supply combined with scheduling that can use the available capacity.

See the [matched experiment and Brrr v1.2 measurements](../../docs/research/throughput-saturation.md#sustained-warm-production-panel-and-brrr-v12) for the detailed definitions, denominators and observations.

## Pauses, restarts and previous work

The production reporting design separates active campaign time, paused time and total elapsed time. Historical payloads and measurements are tracked separately from work generated in the current campaign. Resuming a request must not count a previously committed result twice.

A cold-run report starts from a declared inventory and measurement state. A warm-run report describes the reuse it actually received. Neither should silently credit historical work as new construction or inference.

Compare startup, discovery, mature discovery and finalization separately. Missing telemetry is unknown, not zero.

## Using Brrr today

Run `magicquant pipeline` normally. Look under `<model_dir>/MagicQuant/Metrics/<campaign>/` for the JSONL event stream and its matching `.metrics.json` report. To direct a trace elsewhere, see [pipeline performance tracing](../../docs/commands.md#pipeline-performance-tracing).

**Why can a run with zero new encodings still take time?** Suppose you already have every ingredient for 13 combinations. Tensor Graphing can reuse every weight while the evaluator still has 13 new questions to answer. In the [Qwen4 experiment](../../docs/research/mqe044.md), those scores took 1,000.2 seconds. A later run with compatible scores can skip that work too.

Read elapsed time separately from summed stage durations. A worker preparing the next recipe can overlap an evaluation, and a parent span can already include its children.

The objective is simple: spend less time preparing redundant weights, keep the evaluator supplied, and measure the same candidates with less wasted work.
