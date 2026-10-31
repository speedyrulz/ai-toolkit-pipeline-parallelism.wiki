# Supported Models

The full list, with links, is in the [README](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism#supported-models). This page lists the `arch` value for each family and what to watch out for.

## Architectures

| Family | `arch` values |
|---|---|
| SD 1.5 / SDXL | `sd1`, `sdxl` |
| FLUX | `flux` (FLUX.1, and Flex.1 as `flex1`), `flux_kontext`, `flux2`, `flux2_klein_4b`, `flux2_klein_9b`, `flux3`, `flex2`, `chroma` |
| Qwen-Image | `qwen_image`, `qwen_image_edit`, `qwen_image_edit_plus`, `qwen_image_2` (Qwen-Image 2.1, text-to-image and edit) |
| Z-Image | `zimage`, `zimage_l2p` |
| Other image models | `lumina2`, `hidream`, `hidream_e1`, `hidream_o1`, `omnigen2`, `ernie_image`, `nucleus_image`, `boogu_image`, `boogu_image_edit`, `prx_pixel`, `iris3b`, `anima`, `krea2`, `ming_image`, `mageflow`, `mageflow_edit`, `moss_image`, `fibo2`, `ideogram4` |
| Video | `wan21`, `wan21_i2v`, `wan22_14b`, `wan22_14b_i2v`, `wan22_5b`, `ltx2`, `ltx2.3`, `ltx2.5`, `minimax_h3`, `minimax_h3_ref2va`, `minimax_h3_omni`, `minimax_h3_vsa` |
| Audio | `ace_step_15`, `ace_step_15_xl`, `yue2`; in this fork also `omnivoice`, `qwen3_tts` ([Speech Models](Speech-Models)) |
| LLM | `qwen25_omni`, `qwen38` |
| Experimental | `zeta_chroma` |

The UI also offers variants such as Turbo and edit versions. Picking them in the UI fills in the right `arch` and defaults.

## Things to know

- **Flow-matching models** (FLUX, Qwen-Image, Wan and almost every modern model) need `train.noise_scheduler: flowmatch` and `sample.sampler: flowmatch`. The defaults (`ddpm`) are for SD 1.5 / SDXL.
- **FLUX.1-dev** needs at least 24 GB of VRAM. Set `quantize: true`, and `low_vram: true` if the GPU also drives your displays. The repo is gated, so you need a Hugging Face token.
- **Flex.1 / Flex.2** need `train.bypass_guidance_embedding: true`.
- **Edit models** (Kontext, Qwen-Image-Edit, Qwen-Image 2.1 when editing, HiDream E1, Boogu Edit, Mage-Flow Edit) need [control images](Datasets#control-images-edit-and-instruction-models). Qwen-Image-Edit and Boogu Edit cannot use `unload_text_encoder`, but can use `cache_text_embeddings`.
- **Turbo and distilled models** (Z-Image Turbo, Qwen-Image 2.1 Turbo, Krea 2 Turbo, Ming-Image) train through a *training adapter* (`assistant_lora_path`), which the UI sets for you.
- **Wan 2.2 14B** has two experts (high noise and low noise). `switch_boundary_every` controls how training alternates between them, and a separate LoRA is saved for each.
- **Video models** need `num_frames` above 1 in the dataset.
- **Pixel-space models** (`zimage_l2p`, `prx_pixel`, `iris3b`) have no VAE.
- **Apple Silicon** is experimental.
- **SD 1.5 in YAML:** use `arch: sd1`.
- **SD 2.x v-prediction models:** set `model.is_v_pred: true`. Since 31 Oct 2026 they train with cached latents (the target used to be computed from the pixels).
- **SD / SDXL on two GPUs:** `te_device` and `vae_device` work for these models too. See [Device Placement](Device-Placement).
- **SDXL** can be quantized in this fork (UNet and both text encoders). See [SDXL quantization and compile](Model-Options#sdxl-quantization-and-compile-fork). SD 1.5 cannot.
