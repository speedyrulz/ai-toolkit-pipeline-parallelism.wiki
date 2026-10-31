> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# Sampling Extras

This fork adds these options to the progress samples generated during training. For the standard sampling options, see [Sampling](Sampling).

## Sample-only LoRAs

These extra LoRAs are applied **only while samples are generated**. They are never trained, never merged into your network, and are removed straight afterwards. They are useful for previewing your LoRA together with a style LoRA, a speed LoRA (for example DMD2 or LCM), or a character LoRA you plan to pair it with.

```yaml
sample:
  loras:
    - path: /models/loras/style.safetensors
      strength: 0.7      # default 1.0
      name: style        # optional label for the log
```

- They are attached with hooks, side by side with the network being trained.
- A LoRA that fails to load, or matches no layers of the model, is skipped with a message and is not retried in later rounds.
- Weights that cannot be attached as hooks (norm, convolution and embedding deltas) are patched into the model for the round and restored afterwards. Before 31 Oct 2026 they were dropped without a message.
- They work on a quantized base model without dequantizing it.
- [Identity Eval](Identity-Eval) images and the second-GPU sample helper use them too.

**UI:** **Sample LoRAs** in the **Sample** card. **Add LoRA** opens a file browser, and each LoRA has a **Strength** field (-2 to 3).

## Sigma scheduler: Karras and exponential

`sample.scheduler` changes how the noise levels are spread across the sampling steps.

| Value | Effect |
|---|---|
| `default` | The model's normal schedule. |
| `karras` | Karras spacing: larger steps early, finer steps near the end. |
| `exponential` | Exponential spacing, similar in spirit. |

```yaml
sample:
  sampler: flowmatch
  scheduler: karras
```

- It applies to regular samples **and** to [Identity Eval](Identity-Eval) images.
- Only the sampling scheduler is changed, and only for that round. The scheduler used for training is never touched.
- The model's own time shift is kept; only the step spacing changes.
- The **LCM** sampler supports both. It uses the same steps as ComfyUI's LCM sampler with the matching scheduler: the noise levels are spaced between the model's highest and lowest, and each one is mapped to the nearest training timestep. For example, `lcm` + `exponential` at 8 steps gives timesteps `999, 835, 622, 359, 133, 31, 5, 0`. On long runs, two low-noise steps can land on the same timestep and are merged into one.
- Schedulers that do not support it (DDPM, DDIM, PNDM, `custom_lcm`) print a message and use their default spacing.
- For Identity Eval, a non-default scheduler is part of the calibration fingerprint, so changing it re-runs calibration.

**UI:** the **Scheduler** dropdown under **Sampler** in the **Sample** card.

## LCM sampler in the UI

**LCM** is now in the UI's **Sampler** dropdown (`sample.sampler: lcm`). It only makes sense with LCM-distilled weights or an LCM LoRA, which you can add as a sample-only LoRA above. It works with the `karras` and `exponential` schedulers too, so `lcm` + `exponential` matches the ComfyUI combination.

## Fix: SDXL samples with unloaded text encoders

SDXL sampling no longer crashes when the text encoders are unloaded because embeddings are cached (`unload_text_encoder` / `cache_text_embeddings`).
