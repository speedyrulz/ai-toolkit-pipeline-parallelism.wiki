# Sampling

During training, AI Toolkit generates sample images (or videos or audio) so you can watch the model learn. They are saved in `<training folder>/<job>/samples/` and shown on the job's **Samples** tab.

```yaml
sample:
  sampler: flowmatch
  sample_every: 250
  width: 1024
  height: 1024
  seed: 42
  walk_seed: true
  guidance_scale: 4
  sample_steps: 25
  samples:
    - prompt: "[trigger] holding a sign that says 'I LOVE PROMPTS!'"
    - prompt: "[trigger] in a field of flowers"
      width: 768
      seed: 7
```

| Key | Default | Description |
|---|---|---|
| `sampler` | `ddpm` | **Use `flowmatch` for flow-matching models** (FLUX and most modern models). It must match `train.noise_scheduler`. Others: `ddim`, `euler`, `euler_a`, `dpmsolver`, `lcm` and more. |
| `sample_every` | `100` | Generate samples every N steps. |
| `sample_start_step` | `0` | Do not sample before this step. |
| `width` / `height` | `512` | Sample size. |
| `seed` | `0` | The seed. |
| `walk_seed` | `false` | Add the prompt's index to the seed, so each prompt gets a different seed. |
| `guidance_scale` | `7` | CFG scale. |
| `sample_steps` | `20` | Sampling steps. |
| `neg` | none | Negative prompt (ignored by models without CFG). |
| `network_multiplier` | `1` | LoRA strength used for samples. |
| `num_frames` / `fps` | `1` / `16` | For video models. Videos are saved as animated webp. |
| `format` | `jpg` | The image format. |

## Prompts

Use `samples:`, a list in which each item has a `prompt` and can override any of the keys above (`width`, `height`, `seed`, `neg`, `guidance_scale`, `sample_steps`, `network_multiplier`, `num_frames`, `fps`). For edit models, add `ctrl_img` (the input image).

The older `prompts:` list of plain strings also works, with inline flags:

```yaml
prompts:
  - "a [trigger] cat --w 768 --h 1024 --seed 3 --cfg 4 --steps 30 --n blurry"
```

`--m` sets the network multiplier, `--frames` / `--fps` are for video, and `--ctrl_img` is for edit models.

`first_sample:` (a whole sample block at the process level) can give the step-0 sample different settings.

## Fork additions

[Sampling Extras](Sampling-Extras) covers sample-only LoRAs, Karras / exponential schedulers and LCM in the UI. [Identity Eval](Identity-Eval) adds second-GPU sampling (`sample.helper_gpu`).

Since 31 Oct 2026 the files of one sample round share a time stamp and have a zero-padded index, so they sort in prompt order on the **Samples** tab even when a second GPU renders part of the round. With a separate [`te_device`](Device-Placement), sampling moves only the denoiser and VAE to the training GPU.
