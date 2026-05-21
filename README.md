# Cat Detection Assessment — YOLO26 Training

This repository contains the Week 1 assessment for Unit 6, focusing on training a YOLO26 detector on a custom cat dataset.

## Project Structure
- `m6-04-assessment.ipynb`: Main Jupyter Notebook with all tasks implemented (data inspection, splitting, training, evaluation, and visualization).
- `data.yaml`: Configuration file for the Ultralytics YOLO26 training.
- `runs/cats_v1/weights/best.pt`: The best-performing YOLO26s model checkpoint (mAP@0.5: 0.9176).
- `.gitignore`: Configured to exclude dataset files and large artifacts while preserving the best model weights.

## Reproducing the Results

1. **Prerequisites**:
   Install the required dependencies:
   ```bash
   pip install ultralytics torch torchvision matplotlib pandas pillow opencv-python pyyaml
   ```

2. **Dataset**:
   Place the cleaned dataset in `data/DATA_CLEAN/` with `images/` and `labels/` subdirectories.

3. **Execution**:
   Open `m6-04-assessment.ipynb` and run all cells. The notebook will:
   - Inspect the dataset and visualize samples.
   - Generate `train.txt`, `val.txt`, and `test.txt` splits.
   - Train the `yolo26s` variant for 30 epochs (or resume if a checkpoint exists).
   - Evaluate performance on the test set.
   - Visualize predictions and analyze failure cases.

## Results Summary
- **Model**: YOLO26s
- **mAP@0.5**: 0.9176
- **mAP@0.5:0.95**: 0.7203
- **Precision**: 0.9022
- **Recall**: 0.8674

Detailed analysis and failure cases are documented in the notebook.
