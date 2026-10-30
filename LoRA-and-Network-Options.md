# LoRA and Network Options

The `network:` section sets what kind of adapter you train. **Leave it out entirely for a full fine-tune.**

```yaml
network:
  type: lora
  linear: 32
  linear_alpha: 32
```

| Key | Default | Description |
|---|---|---|
| `type` | `lora` | `lora`, `locon`, `lokr` or `lorm`. |
| `linear` (alias `rank`) | `4` | The LoRA rank. The UI defaults to 32. |
| `linear_alpha` | `1.0` | The LoRA alpha. **Set it explicitly**; it is usually the same as the rank. |
| `conv` / `conv_alpha` | none | Rank and alpha for convolution layers (UNet models such as SDXL). |
| `dropout` | none | LoRA dropout. |
| `transformer_only` | `true` | Only train the transformer's layers. |
| `pretrained_lora_path` | none | Start from an existing LoRA. |
| `split_multistage_loras` | `true` | For two-expert models (Wan 2.2 14B): save a separate LoRA per expert. |

## LoKr

LoKr is a LyCORIS adapter based on a Kronecker product. See the [LyCORIS guidelines](https://github.com/KohakuBlueleaf/LyCORIS/blob/main/docs/Guidelines.md).

```yaml
network:
  type: lokr
  lokr_full_rank: true
  lokr_factor: 8      # -1 = largest possible factor
```

Layer targeting (below) works the same way.

## Training only some layers

`network_kwargs.only_if_contains` trains only modules whose names contain one of the given strings. `ignore_if_contains` excludes them. If a module matches both, it is **ignored**. Names use the diffusers format; check the model's state dict for exact names.

```yaml
network:
  type: lora
  linear: 128
  linear_alpha: 128
  network_kwargs:
    only_if_contains:
      - "transformer.single_transformer_blocks.7.proj_out"
      - "transformer.single_transformer_blocks.20.proj_out"
```

Train only FLUX.1's single blocks:

```yaml
  network_kwargs:
    only_if_contains:
      - "transformer.single_transformer_blocks."
```

Or train everything except them:

```yaml
  network_kwargs:
    ignore_if_contains:
      - "transformer.single_transformer_blocks."
```

## Full fine-tune

Remove the `network:` block. The whole model is then trained and saved. Full fine-tunes need much more VRAM; they typically use a memory-light optimizer such as `adafactor` and a lower learning rate (about `3e-5`). See `config/examples/train_full_fine_tune_flex.yaml` and `train_full_fine_tune_lumina.yaml`.

To merge a LoRA into the base model when saving, set `train.merge_network_on_save: true`.
