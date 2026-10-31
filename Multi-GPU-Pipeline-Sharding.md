> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# Multi-GPU Pipeline Sharding

Pipeline sharding lets one training job use the VRAM of several GPUs by splitting the model's repeated blocks across them. It is meant for models that do not fit on a single card. It is **not** data-parallel training: there is one process, no NCCL and no DDP, and the GPUs take turns rather than working at the same time. It trades speed for memory.

## How it works

- The model's repeated blocks (transformer blocks, or `down_blocks` / `up_blocks` for SD/SDXL UNets) are divided into contiguous runs, one run per GPU, sized by weight bytes.
- Everything else (embeddings, time embeddings, conv in/out, the final layer) stays on the **primary** GPU, and so does the loss.
- Hooks move each block's inputs onto that block's GPU. Gradients flow back the same way through autograd.
- LoRA, LoKr and full-module networks live on the same GPU as the layer they wrap, and so does the network multiplier. (Before 31 Oct 2026 a `lora` network could fail on the first step with a cross-device error; LoKr was unaffected.)
- Quantized weights work. They are moved between GPUs without being dequantized. On SDXL, the UNet is [quantized](Model-Options#sdxl-quantization-and-compile-fork) first, then split.

## Configuration

All keys live under `config.process[0].model`.

| Key | Type | Default | Description |
|---|---|---|---|
| `pipeline_sharding` | bool | `false` | Turn sharding on. |
| `pipeline_devices` | list of str | all visible GPUs | GPUs to use, for example `["cuda:0", "cuda:1"]`. The trainer's own device is always first; if you list it elsewhere it is moved to the front and a message is logged. |
| `pipeline_balance` | list of float | equal | The share of block weight each GPU gets, for example `[0.4, 0.6]`. The values are normalised. It needs one entry per device. |

```yaml
model:
  arch: sdxl
  name_or_path: stabilityai/stable-diffusion-xl-base-1.0
  pipeline_sharding: true
  pipeline_devices: ["cuda:0", "cuda:1"]   # optional
  pipeline_balance: [0.4, 0.6]             # optional: the primary also holds the text encoder and VAE
```

**Tip:** give the primary GPU a smaller share. It also holds the non-block layers, the loss, and (unless moved with [`te_device` / `vae_device`](Device-Placement)) the text encoder and VAE.

## In the UI

On the **Model** card of a new job, for architectures that support it (currently **SDXL** in the UI):

- **Multi-GPU (Pipeline Sharding)** checkbox. It is only shown with 2+ GPUs and is hidden on Mac.
- **GPUs**: GPU #0 is always the primary, and at least one other GPU must stay selected. Selecting every GPU leaves `pipeline_devices` unset.
- **GPU #N Share %** slider (shown with exactly 2 GPUs, 10–90, default 50). It sets `pipeline_balance`.

Turning sharding on clears **Second GPU for Sampling** and **Identity Eval**, because they cannot be combined with it. Turning it off again removes `pipeline_devices` and `pipeline_balance` from the config.

A sharded job is saved with every shard GPU in its GPU list, so the **Queue** shows it under each card it uses, and the job **Overview** labels each GPU's role (primary, shard, sampling helper, scorer).

## Restrictions

The trainer refuses these combinations with a clear error:

- Fewer than 2 GPUs, or a listed GPU that the process cannot see.
- `model.low_vram: true`.
- Transformer layer offloading (`layer_offloading: true` with `layer_offloading_transformer_percent > 0`). Offloading **only the text encoder** is allowed: set `layer_offloading: true` with `layer_offloading_transformer_percent: 0`.
- [Identity Eval](Identity-Eval) or `sample.helper_gpu` (second-GPU sampling).

**`CUDA_VISIBLE_DEVICES`:** the UI pins each job to one GPU with `CUDA_VISIBLE_DEVICES`. `run.py` clears that variable, but only when the config text contains `pipeline_sharding: true` (or the JSON form `"pipeline_sharding": true`), written exactly like that. Spellings such as `True` or `yes` are not recognised, and the job then fails with "not visible to this process".

## Supported architectures

| Architecture | Status |
|---|---|
| SD 1.x / 2.x / SDXL | Supported. Tested on SDXL. Enabled in the UI. |
| Krea 2, MiniMax-H3 | Supported and tested (YAML only). |
| Other models that load through the generic model loader (Qwen-Image, FLUX.2, Wan 2.1/2.2, Z-Image and more) | Should work through the same path. **Untested.** Loading fails with an error if the model does not expose its block list. |
| Older loader paths (old FLUX.1 / SD3 / PixArt classes) | Unknown. |

If you try an untested architecture, please report how it went.
