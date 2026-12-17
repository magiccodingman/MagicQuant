# Original group candidates

## Question and control

Can preserving some source groups improve the measured size and fidelity frontier? Compare the same calibration, reference, evaluation route and discovery policy. Keep the old unspaced and curated frontier separately. A measured tie is a valid result. The [native preservation work](README.md) motivates this experiment.

The pre-export Qwen4 NVFP4 control has 1,295 tensors and 46,025,681,504 bytes. Its 20,480,458,756-byte N-gram component stays fixed. The retained Q8 carrier with all eight active groups set to BF16 matched source payloads within those groups, yet 371 other tensors differed. The whole carrier measured KLD 0.021817. An unchanged group contributes no incremental damage relative to its anchor. The carrier itself can still have measured damage.

## Implementation and reproduction

Use ordinary pipeline discovery. Record the source digest, tensor profile, imatrix, route and selected slots before and after isolation. Compare with an otherwise identical run with `--no-original-group-candidates`. Do not use a saved selection resume key for rediscovery. On Linux `discovery.reuse_compatible_gpu_plan: true` opts into the saved GPU plan compatibility check across small boot-dependent RAM changes. It still requires the matching non-RAM fingerprint and reconstruction of the stored evaluation policy hash. Actual admission uses live hardware.

* Group ID 203 (slot 204) means exact source names. ID 250 already identifies the model reference and could resolve to one global precision. ORG is never passed to the encoder as a type. The manifest carries original names for direct source preservation on clone. Cloning other weights does not transfer measured fidelity.
* The BF16 suppression threshold applies only to explicit precision overrides. The Qwen4 control used 30%. Compressed choices compete with each other under existing dominance and damage rules. No relative damage ratio is inferred from a zero denominator. ORG stays independent of the compressed anchor.
* Collapse equivalent precision choices before the Cartesian product. Check indexed carrier payloads when available. Distinct exact alternatives need matched isolation evidence. A derived universe change invalidates old decisions without changing the identity of compatible physical measurements.
* Compare general KLD and perplexity delta against the same native evaluation. Report full serialized bytes and decision bytes separately. Neither is measured VRAM. Keep hypothesis, predicted rank and measured results separate. No forced winner, export or model publication forms part of this test.

Run the OriginalGroupTests regression cases and the ordinary test suite. Operational timing and comparison belong in the campaign record after measurement.
