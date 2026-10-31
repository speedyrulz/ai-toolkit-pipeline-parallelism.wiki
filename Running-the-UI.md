# Running the UI

The AI Toolkit UI is a web app for creating, starting, stopping and monitoring training jobs, managing datasets, captioning and generating images. Jobs keep running if you close the UI; you only need it to manage them.

## Starting it

If you installed with the [manager](Installation), it starts the UI for you. Otherwise (Node.js 20+ required):

```bash
cd ui
npm run build_and_start
```

This installs the UI's dependencies, sets up its database, builds it, and serves it at `http://localhost:8675` (or `http://<your-ip>:8675` on a server). Run the same command again after updating the repo.

The UI keeps its state in `aitk_db.db` in the repo root.

## Securing the UI

**With no token set, anyone who can reach port 8675 has full access**, including starting jobs and browsing the server's folders. If the UI is reachable from any network you do not fully trust, set the `AI_TOOLKIT_AUTH` token before starting it:

```bash
# Linux / macOS
AI_TOOLKIT_AUTH=super_secure_password npm run build_and_start

# Windows (cmd)
set AI_TOOLKIT_AUTH=super_secure_password && npm run build_and_start

# Windows PowerShell
$env:AI_TOOLKIT_AUTH="super_secure_password"; npm run build_and_start
```

Since 31 Oct 2026 the API also checks its inputs: a job name must be a single folder name (no `/`, `\`, `..` or the characters `: * ? " < > |`), because it becomes a folder that is deleted together with the job, and the dataset image caption and delete routes refuse any path that resolves outside the datasets folder.

## Pages

| Page | What it is for |
|---|---|
| **Dashboard** | A summary of queues, plus GPU and CPU use. |
| **New Job** | The job form. The **Simple** view has cards for Job, Model, Quantization, Target (LoRA/LoKr), Save, Training, Advanced, Datasets, Sample and Validation. Picking a model fills in sensible defaults. **Show Advanced** opens the full YAML config editor. You also choose which GPU(s) the job runs on. |
| **Queue** | Jobs grouped by GPU. Start, stop, edit, clone or delete them. |
| **Job page** | Tabs for **Overview** (live log and progress), **Samples**, **Config File**, **Loss Graph** and **Notes**. In this fork there is also an **Identity** tab when [Identity Eval](Identity-Eval) is on. |
| **Datasets** | Create datasets, upload images, edit captions, auto-caption with a [captioner](Captioning-and-Generation), and download a dataset as a zip. |
| **Generate** | Generate images with any supported model, optionally with LoRAs (alpha). |
| **Settings** | `HF_TOKEN`, and the training, datasets and models folders. |

The **Settings** page warns that the app may modify files in your datasets folder, so keep a backup.

### Settings

| Setting | Default | Used for |
|---|---|---|
| HF_TOKEN | none | Downloading gated Hugging Face models. |
| Training folder | `<ai-toolkit>/output` | Where jobs write checkpoints and samples. |
| Datasets folder | `<ai-toolkit>/datasets` | Where the Datasets page stores datasets. |
| Models path | `<ai-toolkit>/models` | Local models, including ComfyUI-format weights for some models, and the starting folder of the [Model Browser](Model-Browser). |

## How a job runs

When you start a job, the UI writes the config to `<training folder>/<job name>/.job_config.json` and launches `python run.py` on it. Output goes to `log.txt` in the same folder; older logs move to `logs/`. Anything the UI can do, you can also do with a YAML file and the [command line](Configuration).
