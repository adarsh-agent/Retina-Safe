# Datasets

Raw datasets are **not** stored in Git. Download them yourself and extract them
into the folders below (everything inside them is git-ignored, only the
`.gitkeep` files are tracked).

| Folder           | Dataset                | Used for                                     | Expected contents |
| ---------------- | ---------------------- | -------------------------------------------- | ----------------- |
| `data/aptos/`    | APTOS 2019             | DR severity classifier (grades 0-4)           | `train.csv`, `train_images/` |
| `data/idrid/`    | IDRiD segmentation     | Lesion segmentation models                    | `images/`, `masks/<lesion>/` |
| `data/drive/`    | DRIVE                  | Vessel segmentation model                     | `training/`, `test/` (each with `images/`, `1st_manual/`, `mask/`) |
| `data/messidor/` | Messidor-2             | External validation (never trained on)        | `messidor_data.csv`, `images/` |

Each dataset keeps its own licence and terms of use; check them before use.

After placing the APTOS files, verify the layout with:

```bash
python -m Backend.datasets.validate_aptos
```
