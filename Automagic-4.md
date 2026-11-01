> **Fork feature.** Upstream ostris/ai-toolkit ships an `automagic4` whose learning rate runs away on noisy gradients; this fork's file fixes it.

# Automagic 4

`optimizer: automagic4` sets its own learning rate. The rate you give is only the start. Every weight keeps the signs of its last few updates (`polarity_history`, default 8), and once per step the optimizer nudges the rate up or down from how those signs behave. It also takes a smaller step on the most sensitive weights (the timestep path, modulation layers, early attention values), so they are not overcooked at the rate the rest of the model needs.

## The runaway, and the fix

Upstream's v4 compares each weight's sign-flip rate with a "neutral" rate of 51.6%. Gradient noise flips signs 50% of the time, so on a noisy diffusion loss nearly every weight votes "go faster", and the rate climbs about 1.6% per step whatever the loss does: it doubles every 44 to 100 steps until the LoRA turns to noise (upstream issues [#1084](https://github.com/ostris/ai-toolkit/issues/1084) and [#1091](https://github.com/ostris/ai-toolkit/issues/1091)).

This fork's vote is the mean update sign squared minus the flip rate:

- it is exactly **zero on pure noise**, so the rate holds;
- it is **positive on a trend** (updates keep pointing the same way), so the rate rises while there is something to learn;
- it is **negative on overshoot** (signs alternate), so a too-high rate comes back down;
- the rate moves at most `max_vote` (5%) per step.

Measured in this fork (fused, bf16 weights, pure-noise gradients, start 1e-4):

| step | upstream file | this fork |
|---|---|---|
| 100 | 4.3e-4 | 9.9e-5 |
| 200 | 2.0e-3 | 9.7e-5 |
| 300 | 8.2e-3 | 1.03e-4 |

On a real Krea 2 LoRA (160 steps, `max_lr` 1e-3), upstream reached the 1e-3 ceiling by step 100 and stayed there; the fixed version peaked at 6e-4 while the new LoRA learned in one direction, then eased back to 3.2e-4.

Also fixed:

- tensors with an all-zero gradient (LoRA downs while their ups are still zero) no longer drag the sensitivity reference to 1e-15, which stalled training when they were 90% or more of a group;
- one sensitivity reference for the whole optimizer, not one per parameter group;
- a parameter that gets its first gradient late starts at the adapted rate;
- resuming with bf16 weights restores the exact fp32 rate.

## Speed and memory

Weights of the same shape are updated together as one tensor, and a weight larger than `bucket_elems` is processed in row slabs. On an RTX 4060 Ti a Krea 2 rank-16 LoRA step takes 48 ms instead of 594 ms (rank 64: 174 ms instead of 564 ms). A full fine-tune's extra memory over its largest weight drops from 2.8 GB to 61 MB. Optimizer state is about 1 byte per weight at the default `polarity_history` of 8.

## Settings (`optimizer_params`)

| Name | Default | What it does |
|---|---|---|
| `min_lr`, `max_lr` | `1e-8`, `1e3` | Bounds for the rate. **Set `max_lr` to about 10x your start rate**: in fused mode (the default) no gradient clipping runs, and a strong trend can carry the rate far. |
| `polarity_history` | `8` | Updates remembered per weight (2 to 64). |
| `weight_decay` | `0` | Decoupled weight decay. |
| `sensitivity_quantile` | `0.9` | Weights more sensitive than this share of the model take a smaller step. |
| `vote` | `graded` | `graded` (above) or `extremes` (Automagic 3's rule: only unanimous or fully alternating windows vote; about a third of the gain). |
| `max_vote` | `0.05` | Largest rate change per step, in log units (0.05 = 5%). |
| `bucket_elems` | `4000000` | Elements processed at once; bounds the extra memory. |
| `fused` | `true` | Update inside the backward pass. With `false`, `max_grad_norm` and gradient accumulation apply. |
| `step_target` | ignored | Accepted so upstream v4 job configs still load. |

Example:

```yaml
train:
  optimizer: automagic4
  lr: 1e-4
  optimizer_params:
    max_lr: 1e-3
    weight_decay: 1e-4
```

## Notes

- Resuming an `automagic3` run with `automagic4` works; the first step only re-measures sensitivity.
- [Adaptive LR](Adaptive-LR-and-Early-Stopping) can still rescale the rate; the vote takes it from there.
- On MiniMax-H3, the `adaln_proj` layers call their raw weight, so a LoRA placed there gets no gradient: exclude them with `network.network_kwargs.ignore_if_contains: ["adaln_proj"]`.
