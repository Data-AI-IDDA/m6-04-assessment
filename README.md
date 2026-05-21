# Cat Detection with YOLO26

This project trains a YOLO26 object detector to identify cats in images using a custom dataset annotated in YOLO format.

## Dataset

The dataset consists of images and corresponding YOLO annotation files.

Directory structure:

```text
images/
labels/
train.txt
val.txt
test.txt
data.yaml
```

The dataset was split into:

- 70% training
- 15% validation
- 15% testing

using a fixed random seed (`42`).

## Model

Model used:

```text
yolo26n
```

Training configuration:

```python
epochs=50
imgsz=640
batch=8
seed=42
```

Hardware used:

```text
Intel Core i5-11400H
16 GB RAM
NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)
```

## Results

Validation performance:

| Metric       | Value  |
| ------------ | ------ |
| mAP@0.5      | 0.9197 |
| mAP@0.5:0.95 | 0.7141 |

Test performance:

| Metric       | Value  |
| ------------ | ------ |
| mAP@0.5      | 0.9038 |
| mAP@0.5:0.95 | 0.6876 |
| Precision    | 0.9187 |
| Recall       | 0.8566 |

## Reproducing the Training

Install dependencies:

```bash
pip install ultralytics pandas matplotlib pillow
```

Train the model:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    project="runs",
    name="cats_n_50epochs",
    seed=42
)
```

Evaluate on the test set:

```python
metrics = model.val(
    data="data.yaml",
    split="test"
)
```

## Files

- `m6-04-assessment.ipynb` – completed assignment notebook
- `data.yaml` – dataset configuration
- `runs/detect/runs/cats_n_50epochs/weights/best.pt` – trained model checkpoint
