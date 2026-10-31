> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# Adaptive Learning Rate and Early Stopping

Both features build on **validation loss**, so set up [validation](Validation) first. This fork adds them as options inside `train.validation_config`.

## Adaptive learning rate

At every validation, the trainer looks back at the steps since the last validation and asks: *would a different learning rate have done better?*

1. Before each segment it takes a snapshot of the model and optimizer.
2. At the validation step it replays the same segment from that snapshot at other learning rates. The replay uses the **same batches, random state and step numbers**.
3. It keeps whichever run reached the lowest validation loss, and that run's learning rate becomes the new base.

The alternatives are tried in the order `lr ÷ f`, `lr × f`, `lr ÷ f²`, `lr × f²`, clamped to the min/max, with duplicates skipped. The chosen rate is logged as `val/lr` next to `val/loss`.

| Key (under `train.validation_config`) | Type | Default | Description |
|---|---|---|---|
| `adaptive_lr` | bool | `false` | Turn it on. |
| `adaptive_lr_count` | int | `3` | How many learning rates each segment is trained with (1–5). `1` means plain validation. |
| `adaptive_lr_factor` | float | `1.5` | The step factor `f` between candidates. Must be greater than 1. |
| `adaptive_lr_min` | float | `1e-6` | The lowest learning rate allowed. |
| `adaptive_lr_max` | float | `1e-2` | The highest learning rate allowed. |

**Cost:** training takes about `adaptive_lr_count` times as long. The batches buffered for the replay keep their latents in system RAM, not VRAM.

**Restrictions and advice:**
- Cannot be combined with EMA. The trainer refuses to start.
- Use a standard optimizer such as `adamw8bit`. Automagic optimizers already adapt their own learning rate.
- Keep **Save Every** a multiple of **Validate Every**. A save in the middle of a segment can capture a run that is later thrown away.

**UI:** in the **Validation** card, check **Adaptive Learning Rate**. The fields are **Learning Rates**, **LR Step Factor**, **Min LR** and **Max LR**.

## Early stopping

Training stops on its own when validation loss stops improving.

| Key (under `train.validation_config`) | Type | Default | Description |
|---|---|---|---|
| `early_stop_patience` | int | `0` (off) | Stop after this many validations in a row without a new best loss. |
| `early_stop_min_delta` | float | `0.0` | A loss only counts as a new best when it beats the previous best by more than this. |

When it triggers, the training loop ends and the normal end-of-training save runs, so you still get a final checkpoint.

**UI:** **Early Stop Patience** (0 = off) and **Early Stop Min Delta** in the **Validation** card.

## Example

```yaml
train:
  optimizer: adamw8bit
  lr: 1e-4
  validation_config:
    validate_every_n_steps: 100
    resolution: 1024
    validation_sigmas: [0.5]
    validation_items:
      - image_path: /data/val/01.png
        prompt: "photo of sks dog"
    adaptive_lr: true
    adaptive_lr_count: 3
    adaptive_lr_factor: 1.5
    early_stop_patience: 5
    early_stop_min_delta: 0.001
```

## Related fixes

- **Automagic on resume:** when you resume an Automagic (v3/v4) run, its per-parameter learning rates are clamped to the current `optimizer_params.min_lr` / `max_lr`. Lowering `max_lr` before resuming now takes effect.
- **`gradient_accumulation`:** a value of `0`, `null` or anything below 1 is treated as 1, and a message is printed, instead of breaking training.
