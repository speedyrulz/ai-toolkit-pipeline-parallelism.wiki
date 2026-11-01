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
| `gradient_accumulation` | `1` | 1 | Batches to accumulate inside each step before the optimizer update. |
| `gradient_accumulation_steps` | `1` | 1 | The older form: the optimizer steps once every N training steps. Cannot be combined with `gradient_accumulation`. **Fixed 31 Oct 2026:** it used to discard every batch but the last. |
| `lr` | `1e-6` | `1e-4` | Learning rate. **The code default is very low; always set it.** |
| `optimizer` | `adamw` | `adamw8bit` | See below. |
| `optimizer_params` | `{}` | | Extra optimizer arguments, such as `weight_decay`. |
| `lr_scheduler` | `constant` | | `constant`, `constant_with_warmup`, `linear`, `cosine`, `cosine_with_restarts` or `step`. Extra arguments go in `lr_scheduler_params`. |
| `noise_scheduler` | `ddpm` | `flowmatch` | **Use `flowmatch` for FLUX and almost every modern model.** Use `ddpm` for SD 1.5 / SDXL. |
| `timestep_type` | `sigmoid` | | How training timesteps are chosen: `sigmoid`, `linear`, `weighted` or `shift`. Lumina2 uses `lumina2_shift`. |
| `content_or_style` | `balanced` | | Bias towards high noise (`content`, learns composition) or low noise (`style`, learns detail). |
| `dtype` | `fp32` | `bf16` | Training precision. It also sets the model's precision. |
| `gradient_checkpointing` | `true` | `true` | Saves a lot of VRAM at some speed cost. |
| `max_grad_norm` | `1.0` | | Gradient clipping. It also applies to the 8-bit optimizers and Automagic, which keep their gradients in bf16 outside `.grad` (before 31 Oct 2026 the clip was skipped for them without a message). Fused optimizers (`automagic2`, and `automagic3` / `automagic4` with `fused: true`) update the weights inside the backward pass, so neither clipping nor accumulation applies to them; the trainer prints a warning. |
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
| `automagic` (v1–v4: `automagic`, `automagic2`, `automagic3`, `automagic4`) | Adapts the learning rate per parameter on its own. Bounds are set with `optimizer_params.min_lr` / `max_lr`. This fork's `automagic4` fixes upstream's runaway rate: see [Automagic 4](Automagic-4). |
| `prodigyopt`, `prodigy8bit` | Learning-rate-free. An `lr` below 0.1 is replaced with 1.0. |
| `lion` | Needs the `lion-pytorch` package. |

## Fork additions

- [Adaptive Learning Rate and Early Stopping](Adaptive-LR-and-Early-Stopping), driven by validation loss.
- [MiniMax-H3 Teacher Matching](MiniMax-H3-Teacher-Matching).
- `gradient_accumulation` below 1 is treated as 1 instead of failing.
- Automagic clamps its saved learning rates to the current `min_lr` / `max_lr` when you resume.
- [`automagic4`](Automagic-4) holds its rate on noisy gradients instead of climbing until the LoRA turns to noise, and steps about 12x faster.

## Fixes (31 Oct 2026 review)

- `gradient_accumulation_steps` accumulates every batch; it used to keep only the last one, at 1/N of the learning rate.
- `max_grad_norm` is enforced for the 8-bit optimizers and Automagic.
- v-prediction models (`model.is_v_pred: true`) compute the target from the latents, so they train with cached latents.
- `lr_scheduler: step`, and the other schedulers that take `total_iters`, no longer fail at start.
- `noise_scheduler: custom_lcm` can train.
- `dadaptation_adam` builds DAdaptAdam; it used to build the Lion variant.
- Fewer GPU round trips per step: `min_snr_gamma` weighting, the timestep-to-sigma lookups, `prodigy8bit`, `automagic2` and the 8-bit optimizer state. Behaviour is unchanged; steps are a little faster.
- With `gradient_accumulation`, every batch of a step is freed at the end of the step, not only the last one.
