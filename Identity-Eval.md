> **Fork feature.** Not available in upstream ostris/ai-toolkit. Identity Eval replaces the earlier "Character Likeness" scoring; the old `sample.likeness` block was removed.

# Identity Eval

Identity Eval measures, during training, how much the generated person looks like your reference photos, both **face** and **body**. It also checks whether the LoRA is still **flexible** (follows prompts). It uses the scores to rank your checkpoints, so you can pick the best one instead of guessing from sample images.

Design document: [`docs/identity_eval_plan.md`](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/blob/main/docs/identity_eval_plan.md).

## How it works

1. **Baseline.** At step 0 it renders fixed-seed prompt suites (face, body and flex prompts) **with the network off**. That is what the untrained model makes.
2. **Calibration.** It compares the reference photos with each other to learn the **target**: how alike real photos of this person are.
3. **Eval rounds.** Every N sample rounds it renders the same prompts, with the same seeds, with your LoRA on, and scoring workers compare them with the references.
4. **Scores.** For each image slot:

   `score = 100 × (raw − baseline) / (target − baseline)`, clipped to 0–100

   **0** means no better than the untrained model, and **100** means as consistent as the reference photos are with each other. A raw value well above the target triggers a *possible memorization* warning.

Slot scores are combined as the median per pose bin, then the mean across bins. A score is only published when at least 80% of slots are valid and at least 2 bins are covered. **Overall** is a weighted geometric mean of face and body; if either is missing, overall is N/A, not 0.

| Score | How it is measured |
|---|---|
| **Face** | SCRFD face detection. Similarity to same-angle reference faces (front, three-quarter, profile) using CVLFace AdaFace-ViT (60%) and ArcFace glintr100 (40%). Images with no face, two prominent faces, or a face under 48 px are skipped (`NO_FACE`). |
| **Body** | Shoulders to knees only, scale-normalized: SAM 3D Body mesh (30%), SMPL-X T-pose mesh from SMPLest-X (30%), nine SMPL-X body proportions (40%). Skipped for no person, several people, or a person under 256 px tall (`NO_BODY`), or when shoulders or knees are out of frame (`BODY_CROPPED`). |
| **Flex** | The change in SigLIP2 text–image agreement versus step 0. It warns when it drops more than `flex_max_drop`. |

## Checkpoint ranking

A round is **eligible** when identity is published, face ≥ `rank_min_face`, body ≥ `rank_min_body`, and flex has not dropped more than `flex_max_drop`. Eligible rounds are sorted by identity score. The ranking is written to `ranking.json` every round, and the best step is printed when training ends.

## Configuration

The block is `config.process[0].identity_eval`.

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Turn Identity Eval on. |
| `eval_every` | `1` | Evaluate every N **sample rounds**. The final save is always evaluated. |
| `face_references` / `body_references` | first dataset's folder | Folders of reference photos. Identity Eval turns itself off if either is empty. |
| `holdout_references` | `""` | Recorded in `manifest.json`. Not used for scoring yet. |
| `face_gpu` / `body_gpu` | auto | The physical GPU index for each scorer, or `-1` for CPU. Auto: face uses the trainer's GPU; body uses `sample.helper_gpu`, else the trainer's GPU. **Body scoring needs a GPU.** |
| `smplx_model_dir` | `C:/SMPL-X` | Where the SMPL-X model files are. |
| `face_suite` / `body_suite` / `flex_suite` | built-in (6 / 6 / 4 prompts) | Custom prompts. Each item is `"bin \| prompt"` or a dict with `prompt`, `bin`, `seed`, `width`, `height`, `neg`, `sample_steps` and `guidance_scale`. `[trigger]` is replaced. |
| `seed` | `sample.seed` | Slot *n* uses seed + *n*. |
| `face_weight` / `body_weight` | `0.55` / `0.45` | Weights for the overall score. |
| `target_quantile` | `0.75` | The quantile of reference-vs-reference similarity used as the target. |
| `flex_max_drop` | `3.0` | The largest flex drop allowed before a warning, and before a round becomes ineligible for ranking. |
| `rank_min_face` / `rank_min_body` | `70` / `70` | Minimum scores for a checkpoint to be ranked. |
| `wait_at_end_minutes` | `30` | How long to wait for scoring still running when training ends. |
| `evaluator_python` | the trainer's Python | The Python interpreter used for the scoring workers. |
| `backend` | `auto` | `stub` uses a placeholder scorer (for testing). |
| `models` | built-in | Overrides for scorer model locations (`face_pack_dir`, `cvlface_repo`, `aligner_repo`, `flex_model`, `sam3d_body_repo`, `smplestx_repo`, `smplx_model_dir`). |

Eval images use your **sample settings**: sampler, [scheduler](Sampling-Extras#sigma-scheduler-karras-and-exponential), size, steps, guidance, negative prompt and [sample-only LoRAs](Sampling-Extras#sample-only-loras), unless a suite item overrides them.

```yaml
config:
  process:
    - type: sd_trainer
      identity_eval:
        enabled: true
        eval_every: 2
        face_references: /data/me/faces
        body_references: /data/me/body
        smplx_model_dir: /models/SMPL-X
        body_gpu: 1
      sample:
        sample_every: 250
        helper_gpu: 1
```

## Calibration and resuming

The calibration is tied to a **fingerprint** of everything that affects the images: the model, prompt slots, sampler settings, a non-default scheduler, sample LoRAs and their strengths, the reference images, and the scorer versions. When you resume with a matching fingerprint, the saved calibration is reused. If something changed, Identity Eval switches off with `CALIBRATION_INVALID`. To recalibrate, delete `<training folder>/<job>/identity_eval`.

## Second GPU for sampling

`sample.helper_gpu: <physical GPU index>` starts a helper process with its own copy of the base model on a second GPU. It renders part of every sample round, including Identity Eval images. It works with or without Identity Eval. Set it to `-1` or leave it empty for off.

It falls back to the trainer's GPU for full fine-tunes, embeddings, adapters, a refiner, conv networks, and network types other than LoRA/LoKr.

If the helper fails during a round (for example it runs out of memory on the second card), its images are rendered on the trainer's GPU, the helper is shut down, and the run continues without it. The log says `Sample helper failed`. Before 31 Oct 2026 this ended the training run.

**UI:** **Second GPU for Sampling** in the **Sample** card. It is shown when more than one GPU is present and pipeline sharding is off.

## Scoring modes

- **Paused:** a scorer shares the trainer's GPU. Training pauses, the models move to system RAM while scoring runs, and then they move back. The LoRA and optimizer state stay on the GPU.
- **Background:** no scorer is on the trainer's GPU (they are on CPU or the second GPU). Training continues while scoring runs. The next sample round waits if scoring is not finished.

The job form tells you which mode your device choices give.

## Requirements

- Python packages (already in the requirements files): `onnxruntime-gpu>=1.31`, `easydict`, `roma`, `yacs`, `smplx`, `pytorch-lightning`, `braceexpand`.
- **Downloaded automatically** on first use: the insightface `antelopev2` pack; Hugging Face models `minchul/cvlface_adaface_vit_base_kprpe_webface12m`, `minchul/cvlface_DFA_mobilenet`, `google/siglip2-base-patch16-384`, `waanqii/SMPLest-X`, and **`facebook/sam-3d-body-dinov3`. That one is gated: request access on Hugging Face and log in.** The sam-3d-body, dinov3 and SMPLest-X code downloads into `~/.cache/identity_eval/repos`.
- **Manual download (license required):** SMPL-X v1.1 from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de). Place it at `<smplx_model_dir>/smplx/SMPLX_NEUTRAL.npz`, together with `smplx_parts_segm.pkl` and the MANO/FLAME correspondences.

## Restrictions

- Cannot be combined with [pipeline sharding](Multi-GPU-Pipeline-Sharding). The same applies to `sample.helper_gpu`.
- Sampling must be on, because eval rounds follow sample rounds.

## When something fails

Identity Eval turns itself off and training continues when a scoring worker cannot start (for example a wrong `evaluator_python`), when reference preparation or calibration fails, or when the calibration fingerprint no longer matches. The log line starts with `Identity eval disabled`. A failed hand-off of the model to a scorer's GPU is reported once, not as a scoring failure on every image. Before 31 Oct 2026 several of these ended the training run.

## Output files

In `<training folder>/<job>/identity_eval/`:

| File | Contents |
|---|---|
| `manifest.json`, `anchors.json` | Run settings and the calibration (baseline and targets). |
| `status.json` | The current scoring mode, devices and state (shown in the UI). |
| `results.jsonl` | One line per scored round. |
| `ranking.json` | The checkpoint ranking. |
| `calibration/`, `baseline/` | Reference comparisons and step-0 images. |
| `step_XXXXXXXXX/` | The round's images per suite, `per_image.json` and `checkpoint_summary.json`. |
| `worker_face.log`, `worker_body.log` | Scorer logs. |

## In the UI

- **New job → Identity Eval card:** reference folders, SMPL-X folder, scorer devices, eval frequency, custom suites (one `bin | prompt` per line), and whether your device setup pauses training.
- **Job page → Identity tab:**
  - the best checkpoint;
  - the live scoring status;
  - the face, body and overall scores with coverage, plus flex;
  - a per-round table with ranks;
  - side-by-side step-0 and current images per slot, with history;
  - the reference set, including any photos that were excluded and why.
- **Loss graph:** identity scores on a 0–100 axis, plotted as they are (not smoothed like the loss); flex on its own axis.
- **Job overview:** every GPU the job uses, including the sample helper and the scorers.

## Status

Face and body scoring use real models. The design plan still lists a full training run as the final Phase 3 check. The Identity Eval card in the job form still shows old text calling the scorer a placeholder; you can ignore it.
