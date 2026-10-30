# Validation

Validation measures the loss on a fixed set of **held-out** examples, ones that are not in the training data. Training loss jumps around a lot; validation loss is a steadier sign of whether the model is still improving or has started to overfit. It is logged as `val/loss` and shown on the loss graph.

```yaml
train:
  validation_config:
    validate_every_n_steps: 100
    resolution: 1024
    validation_sigmas: [0.5]
    validation_items:
      - image_path: /data/val/01.png
        prompt: "photo of [trigger] in a cafe"
      - image_path: /data/val/02.png
        prompt: "photo of [trigger] hiking"
```

| Key | Default | Description |
|---|---|---|
| `validation_items` | `[]` | Held-out image and prompt pairs. |
| `resolution` | `512` | The size validation images are encoded at. |
| `validate_every_n_steps` | `10` | How often to validate. |
| `validation_sigmas` | `[1.0, 0.75, 0.5, 0.25]` | The noise levels the loss is measured at. Every item is scored at each level with fixed noise, so results are comparable over time. |

Validation runs at the first step and then every N steps. The items' latents, embeddings and noise are prepared once and reused.

**UI:** the **Validation** card on the New Job page. Enabling it fills in `resolution: 1024`, `validate_every_n_steps: 1` and `validation_sigmas: [0.5]`; change **Validate Every** to something larger to keep training fast.

## Fork additions

- [Adaptive Learning Rate and Early Stopping](Adaptive-LR-and-Early-Stopping) use validation loss to tune the learning rate and to stop training automatically.
- [Speech Models](Speech-Models#held-out-validation-for-speech) can validate on a folder of held-out audio clips (`folder_path`).
