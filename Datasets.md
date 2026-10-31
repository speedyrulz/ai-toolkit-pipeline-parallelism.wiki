# Datasets

A dataset is a folder of images (or videos or audio clips), each with a caption in a text file of the same name:

```
my_dataset/
  photo1.jpg
  photo1.txt     ← "a photo of [trigger] standing on a beach"
  photo2.png
  photo2.txt
```

- Images: jpg, jpeg, png, webp.
- Videos: mp4, mov, webm, mkv, avi and more.
- Audio: wav, mp3, flac, ogg, m4a, aac.
- Folders are searched recursively; hidden folders are skipped.
- **You do not need to crop or resize.** Images are downscaled (never upscaled) and grouped into aspect-ratio buckets.
- `[trigger]` in a caption is replaced with the trigger word.
- A caption file may start with a UTF-8 byte-order mark (Windows Notepad writes one); it is stripped rather than tokenized.

In the UI, the **Datasets** page creates dataset folders, uploads images, edits captions and auto-captions.

## Config

`datasets:` is a list, so you can train on several datasets at once.

```yaml
datasets:
  - folder_path: /data/my_dataset
    caption_ext: txt
    caption_dropout_rate: 0.05
    resolution: [512, 768, 1024]
    cache_latents_to_disk: true
```

| Key | Default | Description |
|---|---|---|
| `folder_path` | **required** | The dataset folder. A list of folders becomes one dataset per folder. |
| `caption_ext` | `txt` | The caption file extension (`txt`, `json` or `caption`). JSON captions work with `cache_text_embeddings` (fixed 31 Oct 2026; they used to be replaced by `default_caption`). |
| `default_caption` | none | Used when an image has no caption file. |
| `trigger_word` | the job's trigger word | A per-dataset override. |
| `caption_dropout_rate` | `0.0` | How often the caption is dropped. `0.05` is typical. |
| `shuffle_tokens` / `keep_tokens` / `token_dropout_rate` | off | Shuffle or drop comma-separated tags, keeping the first N. Shuffling and dropout are off while text embeddings are cached, because each caption is encoded once. |
| `resolution` | `512` | One size or a list. A list trains at each resolution. |
| `buckets` / `bucket_tolerance` | `true` / `64` | Aspect-ratio bucketing. |
| `num_repeats` | `1` | Repeat this dataset N times per epoch. Repeats share one cached latent in memory instead of each holding a copy. |
| `random_crop` | `false` | Random crops instead of the center crop. Ignored while latents are cached (a cached latent can hold only one crop); the center crop is used and a message is printed once. |
| `pin_memory` | `false` | Pin the data loader's batches in page-locked RAM for faster copies to the GPU. Set it on the first dataset. **Fixed 31 Oct 2026:** it had no effect before. |
| `cache_latents_to_disk` | `false` | Encode images once and keep them on disk. Saves VRAM and time. Turned off automatically when augmentations are used. |
| `flip_x` / `flip_y` | `false` | Random horizontal / vertical flips. |
| `is_reg` / `loss_multiplier` / `network_weight` | `false` / `1.0` / `1.0` | Regularization datasets and their weight. |

## Control images (edit and instruction models)

Edit models (FLUX.1 Kontext, Qwen-Image-Edit, Qwen-Image 2.1, HiDream E1 and others) learn from **before → after** pairs. Put the target images in `folder_path` and the matching source images, **with the same file names**, in `control_path`:

```yaml
datasets:
  - folder_path: /data/edit/targets
    control_path: /data/edit/sources
```

Some models take several control images (`control_path` as a list, or `control_path_1` … `_3` in the UI). `controls: [depth, line, pose, inpaint, mask]` generates control images automatically; for models that fold the control into the text embedding, they are generated before the embeddings are cached.

A control image that cannot be opened stops the run with an error naming the file. It used to reuse the previous item's control image without saying so.

## Masks

`mask_path` points to a folder of masks with the same file names. White areas get more weight in the loss. `alpha_mask: true` uses the image's alpha channel instead, and `invert_mask` reverses it. An image without an alpha channel (RGB or palette) gives a fully opaque mask instead of an error.

## Video datasets

Set `num_frames` above 1 to train video models (Wan, LTX-2, MiniMax-H3):

| Key | Default | Description |
|---|---|---|
| `num_frames` | `1` | Frames per clip. |
| `fps` | `24` | Frame rate the clip is sampled at. |
| `shrink_video_to_frames` | `true` | Spread `num_frames` across the whole clip. |
| `auto_frame_count` | `false` | Choose the frame count from the clip length. |
| `do_i2v` | `false` | Train image-to-video on models that do both. |
| `do_audio` | `false` | Also train on the video's soundtrack (for example LTX-2). |

## Audio datasets

Audio models read audio files with transcripts or tags in the caption file. In this fork, see [Speech Models](Speech-Models) for OmniVoice and Qwen3-TTS.
