# Captioning and Generation

## Auto-captioning

AI Toolkit can write captions for your dataset with a vision-language model. In the UI, open a dataset on the **Datasets** page and use **Auto Caption**; it runs as a caption job.

| Captioner | Good for |
|---|---|
| Qwen3-VL (2B to 30B, and Qwen3.6-27B) | Images and video. |
| Qwen3.8 27B | Images (large, high quality). |
| Qwen3-Omni, Qwen2.5-Omni | Images, video and audio. |
| Ideogram 4 captioner | Captions in the style Ideogram 4 expects. |
| ACE-Step, MOSS-Music | Music and audio datasets. |

Common options (in a caption job's `caption:` block):

| Key | Default | Description |
|---|---|---|
| `model_name_or_path` | per captioner | Which model to use. In this fork the UI has a [Browse button](Model-Browser). |
| `path_to_caption` | | The dataset folder. |
| `caption_extension` | `txt` | The caption file type to write. |
| `recaption` | `false` | Overwrite existing captions. |
| `caption_prompt` | built-in | The instruction given to the captioner. |
| `max_res` | `512` | The image size the captioner sees. |
| `max_new_tokens` | `128` | The maximum caption length. |
| `quantize` / `low_vram` / `layer_offloading` | | Memory options, as for training. |

## Generate page (Inference Engine)

The **Generate** page (alpha) creates images with any supported model, with optional LoRAs, without starting a training job.

It runs on the **Inference Engine**, a generation server that starts as a job on the GPU you choose. It keeps models loaded between requests and swaps them as needed, reusing shared parts such as the text encoder and VAE. It listens only on `127.0.0.1` and needs a token, and the UI talks to it for you.

## Other built-in tools

| Process `type` | What it does |
|---|---|
| `concept_slider` | Trains concept sliders (also available as **Concept Slider** in the UI's job types). |
| `reference_generator`, `pure_lora_generator`, `batch_img2img` | Batch image generation. |
| `dataset_tools`, `super_tagger` | Dataset utilities. |
