> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# Speech Models: OmniVoice and Qwen3-TTS

This fork adds LoRA training for two text-to-speech models, so you can teach them a custom voice. It also adds held-out validation for speech, and export to merged models that ComfyUI can load.

## Dataset

A folder of audio clips (`.wav`, `.mp3`, `.flac` and so on), each with a transcript in a `.txt` file of the same name:

```
voice/
  clip_001.wav
  clip_001.txt   ← "Hello, this is what I said in clip one."
```

**Cache Latents** must be on for both models.

## OmniVoice (`arch: omnivoice`)

[k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) is a masked discrete-diffusion TTS model: a Qwen3 backbone with 8 audio codebooks at 25 Hz. The LoRA trains the attention and MLP projections of the language-model layers.

**Install** the extra package. `--no-deps` is needed because it pins an old torch version:

```bash
pip install omnivoice==0.2.1 --no-deps
```

The model downloads on first use.

| Key (under `model.model_kwargs`) | Default | Description |
|---|---|---|
| `language` | none | The language tag, for example `en`. The UI default is `en`. |
| `instruct` | none | A style instruction. |
| `prompt_ratio_range` | `[0.0, 0.3]` | The share of each clip used as an audio prompt. |
| `mask_ratio_range` | `[0.0, 1.0]` | The range of the masking ratio. |
| `drop_cond_ratio` | `0.1` | Conditioning dropout. |
| `language_ratio` / `instruct_ratio` / `only_instruct_ratio` | `0.8` / `1.0` / `0.5` | How often the language and instruction are included. |
| `sample_language` / `sample_instruct` | `language` / `instruct` | The settings used for samples. |
| `sample_ref_audio` + `sample_ref_text` | none | Voice-clone samples from a reference clip. |

**UI:** pick **OmniVoice (TTS)** under the audio models. Defaults: lr 1e-4, rank 16 / alpha 32, cache latents on.

## Qwen3-TTS (`arch: qwen3_tts`)

Trains a **custom voice** on a Qwen3-TTS **Base** model. The voice is stored as a named speaker, so after export you pick it by name. The default model is `Qwen/Qwen3-TTS-12Hz-1.7B-Base`; the 0.6B Base works too. Non-Base models are refused, because they have no speaker encoder.

There is no extra install step: the qwen-tts 0.1.1 model code is included in the repo, with fixes so it runs on current transformers.

| Key (under `model.model_kwargs`) | Default | Description |
|---|---|---|
| `speaker_name` | the job name | The name of the new voice. |
| `ref_audio` | the dataset folders | A file or folder of reference audio for the speaker embedding. |
| `recipe` | `fixed` | `fixed`, or `official` (exactly Qwen's `sft_12hz.py`). |
| `sub_talker_weight` | `0.3` | The loss weight of the sub-talker (codebook) head. |
| `sample_language` | `Auto` | The language used for samples. |
| `sample_instruct` | none | A style instruction for samples (1.7B only). |

**UI:** pick **Qwen3-TTS (custom voice)**. Defaults: rank 16 / alpha 16, save dtype fp32.

**In ComfyUI:** load the export with the **Qwen3-TTS Loader** (`local_model_path` = the export folder, precision **fp32**). Then use the **Custom Voice** node with `custom_speaker_name` set to your speaker name. An export of the 1.7B model is about 7.7 GB.

## Limits (both models)

- LoRA only; a full fine-tune save is refused.
- Quantization is ignored, with a warning.
- Layer offloading is not supported.
- Cache Latents is required.

## Exporting for ComfyUI

The ComfyUI nodes for these models cannot load LoRAs, so the trainer can write **merged models** for you.

| Key (under `model.model_kwargs`) | Default | Description |
|---|---|---|
| `comfyui_export_dir` | `""` (off) | Where merged models go, for example `ComfyUI/models/omnivoice` or `ComfyUI/models/Qwen3-TTS`. |
| `comfyui_export_every_save` | `true` | Export at every checkpoint save (in the background). |
| `comfyui_export_keep` | `0` (keep all) | Keep only the newest N exports. The Qwen3-TTS UI default is 3. |
| `comfyui_export_dtype` | `fp32` | `fp32`, `fp16` or `bf16`. **Use fp32.** bf16 rounds away about half of the LoRA's effect. |

If `comfyui_export_dir` is empty, a warning is printed when the model loads. Each export folder is named after the LoRA file and contains a `aitk_*_export.json` marker. Large shared files (such as the OmniVoice audio tokenizer) are **linked, not copied**. Each link is checked from where ComfyUI will load it, trying a WSL symlink, then a symlink, then a junction, and the trainer falls back to copying if none of them works. `\\wsl.localhost\...` destinations are supported.

**Export later from saved LoRAs:**

```bash
python scripts/export_omnivoice_lora.py my_voice.safetensors --dest ComfyUI/models/omnivoice
python scripts/export_qwen3_tts_lora.py my_voice.safetensors --dest ComfyUI/models/Qwen3-TTS --speaker-name me
```

The base model is read from the `config.yaml` next to the LoRA, or from `--base`. `--dtype` defaults to fp32.

## Held-out validation for speech

Put 3–5 clips of the same voice that are **not** in the training set into a folder, with transcripts. The trainer scores them with the training loss at a fixed seed and logs the result as `val/loss`.

```yaml
train:
  validation_config:
    folder_path: /data/voice_val     # replaces validation_items for speech models
    caption_ext: txt                 # default
    seed: 42                         # clip i uses seed + i
    validate_every_n_steps: 100
```

Clips without a transcript are skipped. **UI:** **Validation Folder** in the **Validation** card when a speech model is selected. Validation loss also drives [adaptive LR and early stopping](Adaptive-LR-and-Early-Stopping).
