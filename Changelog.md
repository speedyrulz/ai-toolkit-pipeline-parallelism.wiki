# Changelog

Merges into `main`, newest first. Each entry links the pull request and the wiki pages that describe the change.

## 2026-10-31

- **Automagic 4: fix the learning-rate runaway, 12x faster step** ([#16](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/16)). `automagic4` used to raise its rate about 1.6% per step on noisy gradients until the LoRA turned to noise (upstream #1084, #1091); the new vote is zero on noise, positive on a trend, negative on overshoot, and moves the rate at most 5% a step. Dead LoRA downs no longer stall training, late-joining layers start at the adapted rate, and bf16 resumes keep the exact rate. A Krea 2 rank-16 step takes 48 ms instead of 594 ms; a full fine-tune's extra memory drops from 2.8 GB to 61 MB. Existing configs load (`step_target` is ignored). Pages: [Automagic 4](Automagic-4), [Training Options](Training-Options), [Fork Features](Fork-Features).
- **Codebase review: bug fixes and VRAM / speed optimizations** ([#15](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/15)). 75 files. `gradient_accumulation_steps` kept only the last batch; `max_grad_norm` was skipped for the 8-bit and Automagic optimizers; a `lora` network under pipeline sharding failed on the first step; `te_device` / `vae_device` now work for SD / SDXL and the VAE encodes and decodes on its own device; SDXL fuses `lora_path` before quantizing; float8 weights are no longer inflated to bf16 by dtype casts; JSON captions survive cached text embeddings; `pin_memory` works; `random_crop` with cached latents falls back to the center crop; sample-helper and identity-eval worker failures no longer end a run; sample files sort in prompt order; about a dozen per-step GPU round trips removed; the UI checks job names and image paths. What was found but left alone is in [`docs/codebase_review_2026-10-31.md`](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/blob/main/docs/codebase_review_2026-10-31.md). No training run was part of the change. Pages: [Training Options](Training-Options), [Datasets](Datasets), [Device Placement](Device-Placement), [Pipeline Sharding](Multi-GPU-Pipeline-Sharding), [Model Options](Model-Options), [Sampling](Sampling), [Sampling Extras](Sampling-Extras), [Identity Eval](Identity-Eval), [Running the UI](Running-the-UI).

## 2026-10-30

- **LCM sampler with the exponential and Karras schedulers** ([#14](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/14)). [Sampling Extras](Sampling-Extras#sigma-scheduler-karras-and-exponential).
- **SDXL quantization and the Quantize / Compile card** ([#12](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/12)). [Model Options](Model-Options#sdxl-quantization-and-compile-fork).
- **Slimmer README and a breakdown of fork features** ([#11](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/11)). [Fork Features](Fork-Features).
- **Upstream merge: batch text-embedding caching** ([#10](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/10)). [Training Options](Training-Options) (`cache_text_embeddings`).
- **Karras and exponential sample schedulers** ([#9](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/9)). [Sampling Extras](Sampling-Extras#sigma-scheduler-karras-and-exponential).
- **Browse button for local models** ([#8](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/8)). [Model Browser](Model-Browser).
- **Identity Eval replaces character likeness; second GPU for sampling** ([#7](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/7)). [Identity Eval](Identity-Eval).

## 2026-10-29

- **SDXL sampling with unloaded text encoders** ([#6](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/6)). [Sampling Extras](Sampling-Extras#fix-sdxl-samples-with-unloaded-text-encoders).
- **LCM in the UI's sampler list** ([#4](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/4)). [Sampling Extras](Sampling-Extras#lcm-sampler-in-the-ui).
- **Sample-only LoRAs with per-LoRA strength** ([#3](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/3)). [Sampling Extras](Sampling-Extras#sample-only-loras).
- **Upstream merge: MOSS Image, Qwen 3.8 captioner, Bria Fibo 2.0, Automagic V4, Fast H3 Omni** ([#2](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/pull/2)). [Supported Models](Supported-Models).
