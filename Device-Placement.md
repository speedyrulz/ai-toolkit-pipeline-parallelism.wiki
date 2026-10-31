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
- A VAE on its own device is left there when the trainer prepares the model. Images are encoded and latents decoded **on the VAE's device**, and the result is returned to the training GPU. Control and reference images of edit models are encoded there too.
- **Progress samples:** with a separate `te_device`, only the denoiser and the VAE are moved to the training GPU for a sample round. The text encoder stays where it is instead of being pulled onto a full primary card.
- `train_text_encoder` with a pinned text encoder: the text-encoder LoRA modules follow it to `te_device`.
- With `low_vram: true`, the text encoder loads to CPU instead. The LTX-2 and Z-Image loaders, which used to move it straight back onto the GPU, now leave it there.
- There is no UI control. Set these in the advanced YAML editor.

## Support

| Model | Status |
|---|---|
| Qwen-Image 2.1, MiniMax-H3 | Fully supported: they encode on `te_device` and return the embeddings to the training GPU. |
| SD 1.x / 2.x / SDXL | Supported since 31 Oct 2026: the text encoders and the VAE load, run and (for the text encoders) quantize on the chosen device. **Not yet exercised in a full training run.** |
| Other models on the generic loader | They load onto the chosen device and the VAE runs there. Some wrappers still pull the text encoder onto the training GPU **while encoding prompts**, because their pipelines' `encode_prompt` has no device argument yet. **Untested** per model. |
