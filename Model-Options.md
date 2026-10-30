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
| `accuracy_recovery_adapter` | none | An adapter that recovers accuracy lost by heavy quantization. Can also be written as `qtype: "uint4\|<path>"`. Cannot be combined with an assistant LoRA. |
| `compile` / `block_compile` | `false` | `torch.compile` the model or each block. |
| `model_kwargs` | `{}` | Architecture-specific options. |

`train.dtype` sets the model's precision (`bf16` is typical).

## Quantization types

| Type | Notes |
|---|---|
| `qfloat8` | The default 8-bit type. It changes to `float8` with layer offloading, and to `convrot8` on Apple Silicon. |
| `float8` | Plain 8-bit float. |
| `convrot8`, `convrot4`, `convrotint7` … `convrotint2`, `convrotbitnet`, `convrotw4a8` | Rotation-based quantization for lower bit widths. |
| `uint7` … `uint2` | Integer quantization. Use with an accuracy recovery adapter for the lowest bit widths. |
| `nvfp4` | NVIDIA FP4 (Blackwell). |

## Text encoder memory

Large text encoders use a lot of VRAM. The options, from least to most memory saved:

1. `quantize_te: true`.
2. `layer_offloading` with `layer_offloading_text_encoder_percent`.
3. `train.cache_text_embeddings: true`. Captions are encoded once, before training.
4. `train.unload_text_encoder: true`. Only a blank prompt and the trigger word are encoded, then the text encoder is removed. **Per-image captions are ignored** in this mode.

## Fork additions

- [Multi-GPU Pipeline Sharding](Multi-GPU-Pipeline-Sharding): `pipeline_sharding`, `pipeline_devices`, `pipeline_balance`.
- [Device Placement](Device-Placement): `te_device`, `vae_device`.
