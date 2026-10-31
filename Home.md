# AI Toolkit (pipeline-parallelism fork) Wiki

AI Toolkit is an all-in-one training suite for diffusion models (image, video and audio) that runs on consumer hardware, from a web UI or the command line. This fork is based on [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) and adds multi-GPU pipeline sharding, identity scoring, speech models and more. See **[Fork Features](Fork-Features)**.

## Getting started

1. **[Installation](Installation)**: the AI Toolkit Manager or a manual install.
2. **[Running the UI](Running-the-UI)**: start the web UI and secure it.
3. **[Datasets](Datasets)**: prepare images and captions.
4. **[Configuration](Configuration)**: the job file, running jobs, outputs and resuming.

## Reference

- [Model Options](Model-Options): quantization, offloading, text encoder memory.
- [LoRA and Network Options](LoRA-and-Network-Options): LoRA, LoKr, layer targeting, full fine-tune.
- [Training Options](Training-Options): learning rate, optimizers, schedulers, loss.
- [Sampling](Sampling): progress samples.
- [Validation](Validation): held-out loss.
- [Captioning and Generation](Captioning-and-Generation): auto-captioning, the Generate page, other tools.
- [Supported Models](Supported-Models): `arch` values and per-model notes.

## Fork features

- [Multi-GPU Pipeline Sharding](Multi-GPU-Pipeline-Sharding)
- [Device Placement](Device-Placement)
- [Adaptive LR and Early Stopping](Adaptive-LR-and-Early-Stopping)
- [Identity Eval](Identity-Eval)
- [Sampling Extras](Sampling-Extras)
- [Speech Models](Speech-Models)
- [MiniMax-H3 Teacher Matching](MiniMax-H3-Teacher-Matching)
- [Model Browser](Model-Browser)

## What changed

- [Changelog](Changelog): what each merge into `main` changed, with the wiki pages to read.

## Help

For help with upstream features, ask in the [AI Toolkit Discord](https://discord.gg/VXmU2f5WEU). For problems with fork features, open an issue on [this repo](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/issues).
