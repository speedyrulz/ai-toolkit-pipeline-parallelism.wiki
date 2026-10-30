> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# Text Encoder and VAE Device Placement

`te_device` and `vae_device` pin the text encoder or the VAE to a different device than the one the trainer uses. The usual reason is to free VRAM on the primary GPU, for example when [pipeline sharding](Multi-GPU-Pipeline-Sharding) has filled it, or to keep a large text encoder on a second card.

| Key (under `model`) | Type | Default | Description |
|---|---|---|---|
| `te_device` | str | trainer device | For example `cuda:1`. Where the text encoder is loaded and run. |
| `vae_device` | str | trainer device | For example `cuda:1`. Where the VAE is loaded and run. |

```yaml
model:
  te_device: "cuda:1"
  vae_device: "cuda:1"
```

## Notes

- A text encoder pinned to another GPU is also **quantized on that GPU**.
- A VAE on its own device is left there when the trainer prepares the model.
- With `low_vram: true`, the text encoder loads to CPU instead.
- There is no UI control. Set these in the advanced YAML editor.

## Support

| Model | Status |
|---|---|
| Qwen-Image 2.1, MiniMax-H3 | Fully supported: they encode on `te_device` and return the embeddings to the training GPU. |
| Other models on the generic loader | They load onto the chosen device, but some may move tensors back to the training GPU while encoding. **Untested** per model. |
| SD 1.x / 2.x / SDXL | **Not supported.** These keys are ignored. |
