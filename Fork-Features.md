# Fork Features

This fork follows [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) and merges upstream changes regularly. Everything upstream has is here too. These are the additions:

## Multi-GPU and memory

| Feature | Summary |
|---|---|
| [Multi-GPU Pipeline Sharding](Multi-GPU-Pipeline-Sharding) | Split a model's blocks across several GPUs so it fits when one card is too small. UI toggle for SDXL. |
| [Device Placement](Device-Placement) | `te_device` / `vae_device` move the text encoder or VAE to another GPU, SD / SDXL included. |
| [SDXL quantization and compile](Model-Options#sdxl-quantization-and-compile-fork) | Quantize the SDXL UNet and text encoders, and use Compile Model. The Quantize / Compile card is shown for SDXL. |
| Second GPU for sampling | `sample.helper_gpu` renders samples on a second GPU. See [Identity Eval](Identity-Eval#second-gpu-for-sampling). |

## Training quality

| Feature | Summary |
|---|---|
| [Adaptive LR and Early Stopping](Adaptive-LR-and-Early-Stopping) | Tunes the learning rate from validation loss, and stops when it plateaus. |
| [Automagic 4](Automagic-4) | `automagic4` without upstream's runaway learning rate: holds on noisy gradients, rises on a trend, backs off on overshoot; a 12x faster step. |
| [Identity Eval](Identity-Eval) | Scores face and body likeness against reference photos during training, checks flexibility, and ranks checkpoints. |
| [MiniMax-H3 Teacher Matching](MiniMax-H3-Teacher-Matching) | Trains text-only MiniMax-H3 LoRAs against a teacher that sees reference images or the clip. |

## New models

| Feature | Summary |
|---|---|
| [Speech Models](Speech-Models) | OmniVoice and Qwen3-TTS custom-voice LoRAs, with held-out audio validation and ComfyUI export. |

## Sampling and UI

| Feature | Summary |
|---|---|
| [Sampling Extras](Sampling-Extras) | Sample-only LoRAs with strength, Karras / exponential schedulers (LCM included), LCM in the UI. |
| [Model Browser](Model-Browser) | Browse for local models from the Name or Path fields. |

## Fixes

The [Changelog](Changelog) lists what each merge into `main` changed. The larger fixes:

- **31 Oct 2026 codebase review** ([PR #15](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/15)): `gradient_accumulation_steps` trained on only the last batch; `max_grad_norm` was skipped for 8-bit and Automagic optimizers; a `lora` network under pipeline sharding failed on the first step; SDXL lost a `lora_path` LoRA when quantizing; JSON captions were lost with cached text embeddings; `pin_memory` did nothing; float8 weights doubled in VRAM after a dtype cast; a sample-helper or identity-eval worker failure ended the run; about a dozen GPU round trips per step removed. The full list, with what was found but left alone, is in [`docs/codebase_review_2026-10-31.md`](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/blob/main/docs/codebase_review_2026-10-31.md).
- SDXL sampling works with unloaded or cached text encoders.
- `gradient_accumulation` below 1 is treated as 1.
- Automagic respects `max_lr` after resuming.
- Nested `Timer` blocks no longer stop the wrong timer.
