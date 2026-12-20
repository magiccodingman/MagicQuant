# Using MagicQuant

[Save a selection, combine runs and rebuild an omitted finalist](publication.md).

New to MagicQuant? Start with [Understanding MagicQuant](understanding-magicquant.md), a plain-language explanation of why different tensor recipes matter, how discovery works, and what the measurements mean. The [README](../README.md) gives the project overview and quick start.

## Get started

- [Setup](setup.md): install from NuGet, prepare llama.cpp and Python, set up GPUs, or build from source.
- [Configuration](configuration.md): create a YAML profile and choose your model, storage, discovery anchor, candidate families and preservation policy.
- [Commands](commands.md): run discovery, clone/export and validate predictions.
- [Best practices](best-practices.md): choose scratch disks, use optional external recipes and keep runs reproducible.

## Reuse, publish and operate

- [Manifests and cloning](manifests-and-cloning.md): publish a release, interpret its JSON evidence, or reuse compatible tensor recipes.
- [Guarded Linux execution](operations/guarded-linux-execution.md) supervises bounded single-GPU jobs on shared hosts.
- [Tensor graphing](../wiki/docs/Tensor-Graphing.md): learn how MagicQuant reuses exact tensor payloads and evaluates new recipes without redundant full builds.
- [Adaptive grouping](../wiki/docs/Adaptive-Grouping.md) — how MagicQuant finds new choices inside a group.
- [Brrr performance accounting](../wiki/docs/Brrr-Performance.md): understand preparation, benchmark throughput, readiness and campaign timing.
- [Storage](storage.md): model directories, cached evidence, temporary artifacts and provenance.
- [Measured model showcase](../wiki/showcase.md): published releases and pinned evidence.

## Understand the science

- [Independent components](../wiki/qualified-components.md) explains qualification, resource accounting, and fair external comparisons.

You don't need to read the research before using the CLI. When you want to understand why the engine makes particular decisions, the [technical and research wiki](../wiki/index.md) explains the methods. The [campaign research index](research/README.md) goes deeper into exact experiments, measured results, mechanism rationale, negative findings and open questions.

## Develop or maintain MagicQuant

- [Architecture](architecture.md): code map, service responsibilities and numerical invariants.
- [Extending the code](extending.md): worked examples for contributors.
- [Testing](testing.md): PR checks, package tests and opt-in real-model smokes.
- [Releases](releases.md): automatic versioning and trusted publishing setup.
- [Migration](migration.md): legacy command/config compatibility and repository history.
