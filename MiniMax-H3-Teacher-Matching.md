> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# MiniMax-H3 Teacher Matching

Teacher matching trains a **text-only** LoRA for MiniMax-H3 by learning from a teacher instead of only from the dataset's flow target.

- The **teacher** is the same frozen transformer with your LoRA switched off. It runs (without gradients) under *privileged* conditions that the student never sees, such as reference pictures of the subject, or the clip itself.
- The teacher's prediction replaces the training target.
- The student learns to produce, from text alone, what the teacher produces with the extra references.

The method follows kohya-ss/musubi-tuner's MiniMax-H3 recipe.

Example config: [`config/examples/train_lora_minimax_h3_teacher_matching.yaml`](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/blob/main/config/examples/train_lora_minimax_h3_teacher_matching.yaml).

## Enabling it

```yaml
model:
  arch: minimax_h3_ref2va          # required; any other arch raises an error
  model_kwargs:
    partition: ref2va_pruned       # or ref2va
    teacher_matching: true
    teacher_conditions: subject_ref   # or ref
network:
  type: lora
train:
  cache_text_embeddings: true
```

## The two teachers

| `teacher_conditions` | Teacher sees | Dataset needs |
|---|---|---|
| `subject_ref` | The item's control pictures as `<Picture i>` subject references. | A `control_path` with at least one reference picture per item (same file stem as the target). Targets can be images or video. |
| `ref` (default) | The clip itself (video and soundtrack) as the reference. | `cache_tensors_to_disk: true` and no control images. The example recommends video targets of 2–15 s. |

## Options

All keys go under `model.model_kwargs`.

| Key | Default | Description |
|---|---|---|
| `teacher_matching` | `false` | Turn it on. |
| `teacher_conditions` | `ref` | `ref` or `subject_ref`. |
| `teacher_caption_style` | `musubi` | `musubi`, or `token` (only with `ref`). |
| `teacher_condition_sigma_min` / `_max` | `0.0` / `1.0` | The noise window (before shift) in which the teacher is conditioned. Steps outside it are *anchor* steps that preserve the base model. |
| `teacher_loss_dc_weight` | `1.0` | The weight of per-channel mean (overall colour/palette) differences. |
| `teacher_loss_mag_weight` | `1.0` | The weight of the magnitude term. |
| `teacher_preservation_weight` | `1.0` | The loss weight of anchor steps. |
| `teacher_bleed_strength` | `0.0` | Alias: `dopsd_bleed_strength`. |
| `timestep_focus_prob` / `_min` / `_max` | `0.0` / `0.4` / `0.8` | The probability of sampling timesteps from a focused window, and that window. |
| `dopsd: true` | | Legacy shorthand for `ref` with `token` captions and bleed 1.0. |

Recipes from the example file:
- **`subject_ref`:** `teacher_condition_sigma_min: 0.15`, `teacher_loss_mag_weight: 0.5`, `teacher_loss_dc_weight: 0.3`.
- **`ref`:** `teacher_condition_sigma_max: 0.75`, `teacher_loss_dc_weight: 0.3`, `timestep_focus_prob: 0.5`.

## Restrictions

The trainer refuses to start if:

- the network is not a LoRA;
- `train.do_guidance_loss` is on;
- `diff_output_preservation` or `blank_prompt_preservation` is on;
- `train.cache_text_embeddings` is off.

There is no UI control yet; use the advanced YAML editor.

## What to watch

- Logged values: `teacher/base_sigma`, `teacher/conditioned`, `teacher/anchor_multiplier`, `teacher/video_flow_gap_rms`, and cosine, norm-ratio, DC and AC diagnostics.
- The loss **does not go to zero**, because the teacher and student see different inputs. Judge the run by samples, not by a falling loss.
- Since 31 Oct 2026 the teacher captions are built by a small helper that can be pickled, so the dataloader workers and the per-item copies no longer receive a copy of the whole model. Start-up is faster and uses less system RAM.
