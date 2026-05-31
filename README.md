# Cat Detection — YOLO26 Training

Module 6 assessment: train and evaluate a YOLO26 object detector on a custom cat detection dataset in YOLO format.

## Submitted files

| File | Description |
|---|---|
| `m6-04-assessment.ipynb` | Dataset inspection, splits, Colab training workflow, evaluation, visualizations |
| `data.yaml` | Ultralytics dataset configuration |
| `README.md` | This file |
| `.gitignore` | Excludes local data and large run artifacts |
| [best.pt (Google Drive)](https://drive.google.com/file/d/1e0THF7JW8E953Zm3gj1K4l5bsas_Use9/view?usp=sharing) | Best trained checkpoint (not committed to Git) |

## Dataset

- The dataset is **not** included in this repository.
- Place the cleaned dataset locally at:

```text
data/DATA_CLEAN/
```

- The `data/` directory is listed in `.gitignore` and must not be committed.

## Training environment

Training was completed in **Google Colab** because local YOLO training caused the laptop to overheat and shut down.

| Setting | Value |
|---|---|
| Model | `yolo26n.pt` (COCO-pretrained) |
| Epochs | 30 |
| Image size | 640 |
| Batch size | 8 |
| Seed | 42 |
| Runtime | Google Colab (GPU) |

Training outputs and `best.pt` were saved to Google Drive under `MyDrive/m6-04-assessment/runs/cats_v1/`.

## Metrics

**Test set** (held-out split, from Colab evaluation in the notebook):

| Metric | Value |
|---|---|
| Mean precision | 0.754 |
| Mean recall | 0.786 |
| mAP@0.5 | 0.799 |
| mAP@0.5:0.95 | 0.446 |

Best **validation** metrics during training (epoch 30): precision 0.895, recall 0.796, mAP@0.5 0.893, mAP@0.5:0.95 0.543.

## Reproduce

1. Clone this repository.
2. Create a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
```

3. Install dependencies:

```bash
pip install -U "ultralytics>=8.4.38" torch torchvision matplotlib pandas pillow opencv-python pyyaml
```

4. Download the dataset and place it at `data/DATA_CLEAN/`.
5. Open `m6-04-assessment.ipynb` and run it top-to-bottom.
   - With `LOCAL_SAFE_MODE = True` (default), run Tasks 1–2 locally, then train in the **Colab / Google Drive Training Workflow** section.
6. Download [best.pt from Google Drive](https://drive.google.com/file/d/1e0THF7JW8E953Zm3gj1K4l5bsas_Use9/view?usp=sharing) if you need the trained weights locally.

## Notes

- `best.pt` is stored on [Google Drive](https://drive.google.com/file/d/1e0THF7JW8E953Zm3gj1K4l5bsas_Use9/view?usp=sharing), not in Git.
- The full run folder (`runs/cats_v1/`, including `results.csv` and plots) was copied to Google Drive.
- Large files (`data/`, `runs/`, zip archives, pretrained weights) are intentionally excluded from Git via `.gitignore`.
