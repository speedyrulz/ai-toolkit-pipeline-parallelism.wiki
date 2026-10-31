> **Fork feature.** Not available in upstream ostris/ai-toolkit.

# Model Browser

The fields where you type a model's **Name or Path** have a folder icon (**Browse for a local model**). It opens a file browser so you can pick a local model instead of typing the path.

It appears on:
- the new-job form's **Name or Path** field;
- the **Generate** page's model path;
- the captioner's model fields.

## Using it

- Click a model file (`.safetensors`, `.sft`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin`) to pick it.
- Folders that contain `model_index.json` or `config.json` are marked as models and have a **Select** button. Use this for diffusers-format folders.
- **Use this folder** picks the folder you are in.
- **Up one folder**, **Models folder** and the drive buttons help you get around.
- If the field already holds a local path, the browser opens there.
- When you change folders quickly, a slow listing of an earlier folder cannot replace the one you are looking at.

## Where it looks

The browser lists folders on the **machine running the trainer**, not the computer your web browser is on, which matters when the UI runs on a remote server. With no starting path it opens your models folder, which is the first of these that is set:

1. the `MODELS_PATH` environment variable;
2. the **Models Path** setting on the **Settings** page;
3. `<ai-toolkit>/models`.

## Security note

The browser can list **any folder the server can read**, not only the models folder. It is protected by the same login as the rest of the UI. If the UI is reachable from a network, set `AI_TOOLKIT_AUTH` (see [Running the UI](Running-the-UI)).
