# Model Options

These options go in the `model:` section of the job config. Which model to train is set by `name_or_path` and `arch`. For the list of models, see [Supported Models](Supported-Models).

```yaml
model:
  name_or_path: black-forest-labs/FLUX.1-dev
  arch: flux
  quantize: true
  low_vram: false
```

## Main keys

| Key | Default | Description |
|---|---|---|
| `name_or_path` | **required** | A Hugging Face repo ID or a local path. In this fork the UI has a [Browse button](Model-Browser) for local paths. |
| `arch` | `sd1` | The model architecture, for example `flux`, `qwen_image`, `wan22_14b`. A suffix after `:` (such as `wan21:14b`) is ignored. An unknown arch is an error that lists the valid names. |
| `quantize` | `false` | Quantize the transformer to save VRAM. |
| `qtype` | `qfloat8` | The quantization type (see below). |
| `quantize_te` / `qtype_te` | same as `quantize` / `qfloat8` | The same, for the text encoder. |
| `low_vram` | `false` | Quantize on the CPU. Slower to load, but it needs less VRAM, for example when the GPU also drives your displays. |
| `layer_offloading` | `false` | Keep part of the model in system RAM and stream it to the GPU. |
| `layer_offloading_transformer_percent` / `layer_offloading_text_encoder_percent` | `1.0` | The share of layers to offload: 0 = none, 1 = all. |
| `extras_name_or_path` | `name_or_path` | Where to load the text encoder and VAE from, if different. |
| `assistant_lora_path` | none | A *training adapter*, used to train on turbo or distilled models (the UI sets it for you). |
| `lora_path` | none | A LoRA merged into the base model when it loads. On SDXL in this fork it is merged **before** quantization; with `quantize: true` it used to be lost. |
| `accuracy_recovery_adapter` | none | An adapter that recovers accuracy lost by heavy quantization. Can also be written as `qtype: "uint4\|<path>"`. Cannot be combined with an assistant LoRA. |
| `compile` / `block_compile` | `false` | `torch.compile` the model or each block. |
| `model_kwargs` | `{}` | Architecture-specific options. |

`train.dtype` sets the model's precision (`bf16` is typical).

## Quantization types

| Type | Notes |
|---|---|
| `qfloat8` | The default 8-bit type. It changes to `float8` with layer offloading, and to `convrot8` on Apple Silicon. |
| `float8` | Plain 8-bit float. Its weights are stored as raw bytes, so the trainer's model-wide dtype cast cannot expand them to bf16 (which doubled their VRAM before 31 Oct 2026). |
| `convrot8`, `convrot4`, `convrotint7` … `convrotint2`, `convrotbitnet`, `convrotw4a8` | Rotation-based quantization for lower bit widths. |
| `uint7` … `uint2` | Integer quantization. Use with an accuracy recovery adapter for the lowest bit widths. |
| `nvfp4` | NVIDIA FP4 (Blackwell). |

## Text encoder memory

Large text encoders use a lot of VRAM. The options, from least to most memory saved:

1. `quantize_te: true`.
2. `layer_offloading` with `layer_offloading_text_encoder_percent`.
3. `train.cache_text_embeddings: true`. Captions are encoded once, before training.
4. `train.unload_text_encoder: true`. Only a blank prompt and the trigger word are encoded, then the text encoder is removed. **Per-image captions are ignored** in this mode.

## SDXL quantization and compile (fork)

> **Fork feature.** Upstream ignores `quantize` / `quantize_te` for SDXL and hides the card in the UI.

In this fork, SDXL (and SSD-1B / Vega, which load the same way) honors the quantization settings, and the UI shows the **Quantize / Compile** card for SDXL.

| Setting | What is quantized |
|---|---|
| `quantize` + `qtype` (UI: **Transformer**) | The UNet. `conv_in`, `conv_out` and the time / add embeddings stay full precision, because every image passes through them. With `qfloat8` the conv layers are quantized too; the `convrot*`, `uint*` and `float8` types quantize only linear layers. |
| `quantize_te` + `qtype_te` (UI: **Text Encoder**) | Both CLIP text encoders, on their own device. |

```yaml
model:
  arch: sdxl
  name_or_path: stabilityai/stable-diffusion-xl-base-1.0
  quantize: true
  qtype: qfloat8
  quantize_te: true
  qtype_te: qfloat8
```

- Quantization is off by default for SDXL.
- LoRA, LoCon (`network.conv`) and LoKr train on top of quantized layers.
- It works with [pipeline sharding](Multi-GPU-Pipeline-Sharding): the UNet is quantized first, then split across the GPUs.
- A base LoRA given in `lora_path` is fused into the UNet before it is quantized.
- `te_device` / `vae_device` work for SDXL too; see [Device Placement](Device-Placement).
- **Compile Model** works too. SDXL has no transformer block list, so per-block compile falls back to compiling the whole UNet, and the log says so. The first steps are slow while it compiles.
- It has been tested on a small SDXL test model, but not yet measured on full SDXL training runs.

## Fork additions

- [Multi-GPU Pipeline Sharding](Multi-GPU-Pipeline-Sharding): `pipeline_sharding`, `pipeline_devices`, `pipeline_balance`.
- [Device Placement](Device-Placement): `te_device`, `vae_device`.
- [SDXL quantization and compile](#sdxl-quantization-and-compile-fork), described above.
