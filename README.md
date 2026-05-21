# Cat Detection — YOLO26 Training Assessment

This repository contains the Week 1 Unit 6 assessment notebook for training a YOLO26 detector on the cat detection dataset.

## Files

- `m6-04-assessment.ipynb` — main notebook
- `data.yaml` — Ultralytics dataset configuration
- `.gitignore` — excludes the local dataset and large artifacts
- `runs/cats_v1/weights/best.pt` — best trained checkpoint, committed only if small enough

## Reproduce

1. Download the dataset from the course Google Drive.
2. Place the cleaned dataset at:

```text
data/DATA_CLEAN/
```

3. Install requirements:

```bash
pip install -U "ultralytics>=8.4.38" torch torchvision matplotlib pandas pillow opencv-python pyyaml
```

4. Run the notebook top-to-bottom.

## Model Choice

The first run uses `yolo26n` because it is the fastest and smallest YOLO26 variant, making it a safe baseline for limited hardware and future Docker/ONNX deployment.
