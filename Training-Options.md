# Training Options

These options go in the `train:` section of the job config. The defaults below are the code defaults. The UI and the example configs use more practical values, shown in the *Typical* column.

```yaml
train:
  batch_size: 1
  steps: 3000
  gradient_accumulation: 1
  lr: 1e-4
  optimizer: adamw8bit
  noise_scheduler: flowmatch
  timestep_type: sigmoid
  dtype: bf16
  gradient_checkpointing: true
  cache_text_embeddings: false
```

## Main keys

| Key | Default | Typical | Description |
|---|---|---|---|
| `steps` | `1000` | 2000–4000 | Total training steps. |
| `batch_size` | `1` | 1 | Images per step. |
| `gradient_accumulation` | `1` | 1 | Steps to accumulate before each optimizer update. |
| `lr` | `1e-6` | `1e-4` | Learning rate. **The code default is very low; always set it.** |
| `optimizer` | `adamw` | `adamw8bit` | See below. |
| `optimizer_params` | `{}` | | Extra optimizer arguments, such as `weight_decay`. |
| `lr_scheduler` | `constant` | | `constant`, `constant_with_warmup`, `linear`, `cosine`, `cosine_with_restarts` or `step`. |
| `noise_scheduler` | `ddpm` | `flowmatch` | **Use `flowmatch` for FLUX and almost every modern model.** Use `ddpm` for SD 1.5 / SDXL. |
| `timestep_type` | `sigmoid` | | How training timesteps are chosen: `sigmoid`, `linear`, `weighted` or `shift`. Lumina2 uses `lumina2_shift`. |
| `content_or_style` | `balanced` | | Bias towards high noise (`content`, learns composition) or low noise (`style`, learns detail). |
| `dtype` | `fp32` | `bf16` | Training precision. It also sets the model's precision. |
| `gradient_checkpointing` | `true` | `true` | Saves a lot of VRAM at some speed cost. |
| `max_grad_norm` | `1.0` | | Gradient clipping. |
| `loss_type` | `mse` | | `mse`, `mae`, `pseudo_huber`, `wavelet`, `stepped` and more. |
| `ema_config` | off | | `{use_ema: true, ema_decay: 0.99}` keeps an exponential moving average of the weights. |
| `cache_text_embeddings` | `false` | | Encode captions once before training, then free the text encoder. Plain-text captions are encoded 16 at a time for models that support it, which speeds up caching with large text encoders. |
| `unload_text_encoder` | `false` | | Encode only a blank prompt and the trigger word, then remove the text encoder. Per-image captions are ignored. |
| `train_text_encoder` | `false` | | Also train the text encoder (older models). |
| `noise_offset` | `0.0` | | Noise offset, for SD-era models. |
| `min_snr_gamma` | none | | Min-SNR loss weighting. |
| `diff_output_preservation` | `false` | | Keeps the model's normal output for the class word (set `diff_output_preservation_class`, for example `person`) so the LoRA does not overwrite it. |
| `bypass_guidance_embedding` | `false` | | Required for Flex.1 / Flex.2. |
| `switch_boundary_every` | `1` | | For two-expert models: how often to switch between the high-noise and low-noise expert. |
| `skip_first_sample` / `disable_sampling` | `false` | | Skip the step-0 sample, or all sampling. |

## Optimizers

| Name | Notes |
|---|---|
| `adamw8bit` | The usual choice for LoRAs. Low memory. |
| `adamw`, `adam`, `adagrad` | Standard PyTorch optimizers. |
| `adam8bit`, `lion8bit`, `ademamix8bit` | bitsandbytes 8-bit optimizers. |
| `adafactor` | Very low memory; good for full fine-tunes. |
| `automagic` (v1–v4: `automagic`, `automagic2`, `automagic3`, `automagic4`) | Adapts the learning rate per parameter on its own. Bounds are set with `optimizer_params.min_lr` / `max_lr`. |
| `prodigyopt`, `prodigy8bit` | Learning-rate-free. An `lr` below 0.1 is replaced with 1.0. |
| `lion` | Needs the `lion-pytorch` package. |

## Fork additions

- [Adaptive Learning Rate and Early Stopping](Adaptive-LR-and-Early-Stopping), driven by validation loss.
- [MiniMax-H3 Teacher Matching](MiniMax-H3-Teacher-Matching).
- `gradient_accumulation` below 1 is treated as 1 instead of failing.
- Automagic clamps its saved learning rates to the current `min_lr` / `max_lr` when you resume.
