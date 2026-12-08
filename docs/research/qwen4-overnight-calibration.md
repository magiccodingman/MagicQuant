# Qwen4 overnight calibration recovery

This work followed the [single-GPU recovery](qwen4-single-gpu-recovery.md). The owner temporarily authorized both accelerators from 2026-12-05 22:45:21 EST until 2026-12-06 10:45:21 EST. An absolute systemd timer and bounded driver runtime stopped physical work no later than 10:15:21 EST. The controller actually finished at approximately 01:23 EST. The historical 898/2,936-chunk checkpoint and owner corpus were independently verified. No dual-GPU statistics were merged into it.

The cleaned host had approximately 88 GiB available RAM and 75.3 GiB occupied swap. Scope configuration was 36/44 GiB high/max, zero swap and 300% CPU. Temporary dual-GPU layer splitting used 45/55 with independent free-VRAM reserves of 4 GiB on GPU 0 and 3 GiB on GPU 1. The [Linux launcher](../operations/guarded-linux-execution.md) change `292d5f55e52de829713051b009460af8a36f2a34` validates and monitors each explicitly authorized device. All five GitHub checks passed at that revision.

| Trial | Runtime to stop | Result |
| --- | --- | --- |
| Root source, 12 layers on GPU 1 | 166.38 s | Global pressure did not recover during the second backoff |
| Root source, 32 dual layers | 110.38 s | GPU 0 fell below its reserve at 3,727 MiB free |
| Root source, 28 dual layers | 39.12 s | One 29.21 s collector pass, then 10.89% global memory full PSI before checkpoint promotion |
| Staged source, 28 dual layers | 104.53 s | Sustained host swap-out with 5,230/9,685 MiB free on GPU 0/1 |
| Staged source, 12 layers on GPU 1 | 25.05 s | Global memory full PSI reached 10.91% before the first chunk |

The first dual admission expired before model load; the retry admitted after a longer read-only quiet window. Independent scope memory headroom and per-device protections remained in force. The 112,810,987,968-byte source was staged to an NVMe separate from the root/swap device. The complete byte-range verification matched the original native source associated with SHA-256 `c5848226a9b7d30f2c487f1df6164f9fd3adc25299db286d5c25db1db7a9083a`. Range verification resumed at lower read bandwidth after an interrupted whole-file hash and an interrupted faster range pass. The source was promoted only after every byte matched. This ruled out root-model/swap device co-location as a sufficient fix on this host. It did not identify which processes caused host swapping.

No new durable calibration chunks, compatible native reference, normalized external score or ordinary-production rehearsal were qualified. The authoritative calibration checkpoint remains 898/2,936, SHA-256 `12bc76704fb8aaa104a36c5ae48b0b8f283a7371f4b2abb42eeaf35924820bd2`. No sustained throughput estimate is supported. Both GPUs were released. Future physical work returns to dedicated GPU 1 and requires a materially more stable host pressure window or a non-contentious execution host. Use the original numerical route and a validated copy of the seed; retain its known compatibility controls. The verified staged source can support that test without repeating the copy. No campaign or model publication was launched.
