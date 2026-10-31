# Configuration and Running Jobs

Every job, whether it is started from the UI or the command line, is defined by one config file (YAML or JSON). The best starting points are the files in [`config/examples/`](https://github.com/speedyrulz/ai-toolkit-pipeline-parallelism/tree/main/config/examples).

## Running a job from the command line

```bash
python run.py config/my_lora.yaml
```

- Give several files to run them one after another. Add `-r` / `--recover` to keep going when one fails.
- `-n NAME` replaces the `[name]` tag in the config.
- `-l log.txt` also writes the output to a log file.
- A bare name such as `my_lora` is looked up in `config/` (trying `.json`, `.jsonc`, `.yaml` and `.yml`).
- A `.env` file in the repo root is loaded first. You can put `HF_TOKEN` there.

## File structure

```yaml
job: extension
config:
  name: my_lora_v1              # used for the output folder and file names
  process:
    - type: sd_trainer          # the UI writes diffusion_trainer; both train LoRAs
      training_folder: output
      device: cuda:0
      trigger_word: p3r5on      # optional
      network:  { ... }         # see LoRA and Network Options
      save:     { ... }         # see below
      datasets: [ ... ]         # see Datasets
      train:    { ... }         # see Training Options
      model:    { ... }         # see Model Options
      sample:   { ... }         # see Sampling
meta:
  name: "[name]"
  version: "1.0"
```

| Section | Page |
|---|---|
| `model` | [Model Options](Model-Options) |
| `network` | [LoRA and Network Options](LoRA-and-Network-Options) |
| `train` | [Training Options](Training-Options) |
| `datasets` | [Datasets](Datasets) |
| `sample` | [Sampling](Sampling) |
| `train.validation_config` | [Validation](Validation) |
| `identity_eval` (fork) | [Identity Eval](Identity-Eval) |

### Trigger word

`trigger_word` is copied to every dataset that does not set its own. In captions and sample prompts, `[trigger]` is replaced with it. If a caption or prompt does not contain the trigger word at all, it is added at the start.

## Save options (`save`)

| Key | Default | Description |
|---|---|---|
| `save_every` | `1000` | Save a checkpoint every N steps. |
| `dtype` | `float16` | The precision of saved weights. |
| `max_step_saves_to_keep` | `5` | Older step checkpoints are deleted. |
| `save_format` | `safetensors` | Or `diffusers` (used for full fine-tunes of some models). |
| `push_to_hub` / `hf_repo_id` / `hf_private` | `false` / none / `false` | Upload to Hugging Face. |

## Output folder

A job writes to `<training_folder>/<name>/`:

| File | Contents |
|---|---|
| `config.yaml` | The config, as resolved. |
| `<name>_000000250.safetensors` … | Step checkpoints. The final one is `<name>.safetensors`. |
| `optimizer.pt` | Optimizer state, used for resuming. |
| `samples/` | Sample images, named `<time>_<step>_<index>.<ext>`. Every image of one round shares the time stamp and the index is zero-padded, so the files sort in prompt order (also with the [second-GPU sample helper](Identity-Eval#second-gpu-for-sampling)). |
| `loss_log.db` | The loss history shown in the UI's loss graph. |
| `log.txt`, `.job_config.json` | The log and config of jobs started from the UI. |

## Stopping and resuming

To resume, run the same config again, with the same `name` and `training_folder`. The newest checkpoint and `optimizer.pt` are loaded, and training continues from the saved step. You can stop with **Ctrl+C** at any time, **but not while it is saving**, because that can corrupt the checkpoint.

- `train.start_step` forces a step number.
- `network.pretrained_lora_path` starts a new run from an existing LoRA.

## Other process types

Besides training, the `type` can select other built-in tools:
- concept sliders: `concept_slider`;
- captioners: see [Captioning and Generation](Captioning-and-Generation);
- dataset tools: `dataset_tools`;
- batch generators: `reference_generator`, `batch_img2img`;
- the Inference Engine that the Generate page uses.
