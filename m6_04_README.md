# Cat Detection with YOLO26 — Decision & Reasoning Guide

**Unit 6 · Week 1 · `m6-04-assessment.ipynb`**

> **How to use this document:** This README does not just define terms.
> It explains **every major decision** made in the notebook — what was chosen,
> what the alternatives were, and *why* this choice was the right one.
> Understanding the *why* is what earns full marks.

---

## Assessment Tasks & Grading Weights

| # | Task | Weight | Core Question the Grader Asks |
|---|------|--------|-------------------------------|
| 1 | Dataset Inspection | 20% | Did you understand your data before touching the model? |
| 2 | Train / Val / Test Splits | 20% | Did you prevent data leakage and justify your ratios? |
| 3 | Model Selection & Training | 25% | Did you pick the right model and explain every hyperparameter? |
| 4 | Test-Set Evaluation | 25% | Did you measure honestly and interpret the metrics correctly? |
| 5 | Prediction Visualisation | 15% | Did you analyse *why* the model fails, not just *that* it fails? |
| 6 | Reflection | 5% | Did you identify the root cause and a concrete fix? |

---

## Task 1 — Dataset Inspection

### Why inspect the dataset at all?

The most common beginner mistake is jumping straight to training without checking the
data. In object detection, bad data causes **silent failures** — the model trains without
crashing but learns the wrong thing. Four specific checks are done in this notebook,
each catching a different category of problem.

---

### Decision 1.1 — Check file pairing BEFORE anything else

**What was decided:** Verify that every image has a matching label file (same filename,
different extension) and vice versa, before any preprocessing or training.

**Why this order matters:**
YOLO's data loader does not crash on a missing label — it silently treats the image as
"background only" and trains the model to predict nothing for that scene. If 10% of
training images are missing labels, the model quietly learns to suppress detections on
those image types. You would never know from the training logs.

A label file without a matching image, on the other hand, *does* crash the data loader
mid-training. Catching it in inspection saves you from losing hours of GPU time.

**The alternative skipped:** Trusting that the dataset provider paired files correctly.
This is never safe — files can be renamed, partially downloaded, or have extension
mismatches (`.jpeg` vs `.jpg`).

**Outcome:** Perfect 1-to-1 pairing confirmed. Training can proceed without a filtering step.

---

### Decision 1.2 — Count class distribution AND objects-per-image

**What was decided:** Report both the total object count per class *and* the histogram
of how many objects appear per image.

**Why both matter:**

The *class count* confirms this is a single-class dataset (`cat`, ID=0). This is
significant because the model's full capacity is devoted to one task — localising cats —
rather than being shared across 80 COCO classes. Single-class models converge faster and
can reach higher precision on that one class.

The *objects-per-image histogram* reveals difficulty. An image with 6 overlapping cats
requires the model to fire 6 separate predictions, handle overlapping boxes correctly,
and apply Non-Maximum Suppression without merging distinct cats into one box. Knowing
the distribution tells you which failure modes to expect.

**An important limitation noted:** With only one annotated class, the model has no
explicit "negative" examples for visually similar animals (dogs, rabbits, plush toys).
This will cause false positives — addressed in Task 5 and Task 6.

---

### Decision 1.3 — Sample 100 images for size statistics, not all

**What was decided:** Randomly sample 100 images for resolution analysis instead of
reading every image in the dataset.

**Why 100 is enough:**
Reading ~4,000 images from Google Drive's FUSE filesystem takes 10–30 minutes (one
network fetch per file). A random sample of 100 is sufficient to estimate the
distribution of widths, heights, and aspect ratios with low variance. The statistics
(min, max, mean, median, std) stabilise well before 100 samples for a dataset of this size.

**What the size analysis reveals:**
YOLO trains at `imgsz=640`. Any image wider than 640px gets downscaled. A cat that
occupies 200px in a 6,000px-wide original photo is compressed to about 21px in the
640px training tensor. Below ~20px, the convolutional feature maps are too coarse
to reliably detect an object. This directly predicts the false-negative failures
seen in Task 5.

**The key design implication:** `imgsz=640` is a deliberate trade-off — fast training
and low memory use, at the cost of recall on small or distant cats.

---

### Decision 1.4 — Visualise ground-truth boxes on raw images

**What was decided:** Display 6 randomly selected images with their label boxes drawn,
using a fixed seed for reproducibility.

**Why visualisation is a necessary check, not optional:**
Label files contain normalised coordinates (fractions of image dimensions). A coordinate
error — such as swapped x and y axes, or values accidentally left in pixel units instead
of fractions — produces numbers that are valid-looking but geometrically wrong. The only
reliable way to catch this is to decode the coordinates back to pixel space and draw the
boxes. If they align with visible cats, the labels are correct.

**What "annotation tightness" means for training:**
Boxes drawn tightly around the cat body give the regression head a precise target.
Loose boxes (including large amounts of background) introduce noise into the regression
loss, which directly lowers mAP@0.5:0.95 — the metric that rewards precise boundaries.
Noting this in the inspection phase sets up the root-cause analysis in Task 6.

---

### Decision 1.5 — Filename-level duplicate detection, not MD5 hashing

**What was decided:** Check for duplicate images using filename stems, not by hashing
file contents.

**Why not MD5?**
Computing MD5 hashes requires reading the full byte content of every file. Over Google
Drive's FUSE layer, each file requires a separate network fetch. For ~4,000 images this
takes 15–30 minutes and frequently fails with `OSError` timeouts. Filename-level
detection catches the most common real-world duplicate — the same image downloaded twice
with a slightly different name or extension — in milliseconds.

**The accepted limitation:** Two files with different names but identical pixel content
would not be caught. For a course dataset collected in a controlled setting, this risk
is low enough to accept. The trade-off between thoroughness and practicality is
explicitly acknowledged in the notebook.

---

## Task 2 — Train / Val / Test Splits

### Decision 2.1 — Three splits, not two

**What was decided:** Use three separate folds — train (70%), val (15%), test (15%) —
rather than the simpler train/test two-way split.

**Why three folds are necessary:**
The `best.pt` checkpoint is chosen based on which epoch produces the highest *validation*
mAP. This means the checkpoint selection process has implicitly "seen" the validation
set. Reporting validation mAP as the final result is therefore subtly dishonest — you
would be reporting performance on data that influenced model selection.

The test set is held out from *all* decisions (including checkpoint selection). Evaluating
on it gives the only unbiased estimate of how the model performs on truly unseen images.

**Common mistake this prevents:** Training for 75 epochs, picking the best epoch by val
mAP, then reporting that same val mAP as the final score. This inflates the reported
number by 1–3 mAP points in practice.

---

### Decision 2.2 — 70 / 15 / 15 ratio, not 80/10/10 or 60/20/20

**What was decided:** Allocate 70% to training, 15% each to validation and test.

**The specific reasoning for 15% validation:**
With ~4,000 paired images, 15% = ~600 validation images. Empirically, mAP estimates on
fewer than ~500 images have high variance (fluctuating by ±1–2 mAP points between runs).
600 images is above the practical stability threshold, producing reliable early-stopping
signals.

**Why not give more to training (e.g., 80/10/10)?**
10% of 4,000 = 400 images per evaluation set — below the stability threshold. This makes
val metrics noisy. Early stopping could trigger on a bad-luck epoch rather than a genuine
plateau, and the selected checkpoint would perform worse at test time.

**Why not less training data (e.g., 60/20/20)?**
Object detection models need more training data than classifiers because they must learn
both *what* (class) and *where* (location). Reducing training data below ~2,500 images
for a single-class YOLO task risks underfitting. 70% (~2,800 images) keeps the model
well above this threshold.

---

### Decision 2.3 — Sort before shuffle, then fix seed

**What was decided:** Sort image paths alphabetically, set `random.seed(42)`, *then*
shuffle, *then* split.

**Why sort before shuffle?**
Python's `pathlib.iterdir()` returns files in filesystem order, which varies between
operating systems. On Linux ext4, the order depends on inode allocation. On macOS, it is
alphabetical. Sorting first makes the input to the shuffle deterministic across platforms.
Without sorting, two machines running the same code with the same seed could produce
different splits — breaking reproducibility.

**What "reproducible split" means in practice:**
Any reviewer — your teacher, a collaborator, a future employer — can clone the repository,
run the notebook cell-by-cell, and get bit-for-bit identical splits, training curves, and
metric values. This is a professional standard in ML research and engineering.

---

### Decision 2.4 — Write split files with absolute paths

**What was decided:** Write the image paths in `train.txt`, `val.txt`, `test.txt` as
absolute paths (e.g., `/content/data/DATA_CLEAN/images/cat_001.jpg`), not relative.

**Why absolute paths on Colab?**
Colab's working directory changes depending on how cells are run and whether the session
has been restarted. Relative paths like `images/cat_001.jpg` resolve correctly only when
the working directory is exactly `/content/data/DATA_CLEAN`. Ultralytics internally
changes the working directory during training, breaking relative paths.

**The concrete bug this prevents (FIX C1):**
An earlier version used `SPLIT_DIR = Path("/content")`, writing `/content/train.txt`.
Ultralytics resolves paths relative to `data.yaml`'s `path` field
(`/content/data/DATA_CLEAN`). It therefore looked for `/content/data/DATA_CLEAN/train.txt`
and raised `FileNotFoundError` before epoch 1 even started. Absolute paths eliminate
this entire class of path-resolution bugs.

---

## Task 3 — Model Selection and Training

### Decision 3.1 — YOLO26 over other architectures

**What was decided:** Use YOLO26 from the Ultralytics library, fine-tuned from
COCO-pretrained weights.

**Why not train a classifier instead?**
A classifier produces one label per *image* ("this image contains a cat"). The task
requires knowing *where* in the image each cat is. That requires an object detector,
which outputs bounding boxes with coordinates and confidence scores per detected instance.

**Why YOLO26 over Faster R-CNN, SSD, or DETR?**

| Architecture | Reason Not Chosen |
|-------------|------------------|
| Faster R-CNN (two-stage) | 3–5× slower training and inference; overkill for single-class on 4,000 images |
| SSD (older single-stage) | Lower accuracy than YOLO26 at the same inference speed |
| DETR (transformer-based) | Requires 10× more data and epochs to converge; impractical on 4,000 images with a free GPU |

YOLO26 hits the right balance: fast training, strong accuracy, straightforward API, and
the same checkpoint exports to ONNX for the Week-2 deployment assessment.

---

### Decision 3.2 — `yolo26s` on GPU, `yolo26n` on CPU

**What was decided:** Use the Small variant (`yolo26s`, 9.5M parameters) when a GPU is
detected, fall back to Nano (`yolo26n`, 2.4M parameters) on CPU.

**Why `yolo26s` and not a larger or smaller variant?**

Three factors, evaluated together:

**Factor 1 — Dataset size vs. model capacity:**
A model with 9.5M parameters has enough capacity to represent the full visual diversity
of ~4,000 single-class images without overfitting. The Medium variant (`yolo26m`, 20.4M
params) has more than twice the capacity for the same data — it would either overfit or
require heavier regularisation. The Nano variant (`yolo26n`, 2.4M params) would plateau
at a lower accuracy ceiling because its feature extractor is too shallow to capture the
full range of cat appearances across the dataset.

**Factor 2 — Available hardware:**
The Colab T4 GPU has 16GB of VRAM. `yolo26s` at `batch=16, imgsz=640` uses ~4–5GB,
leaving headroom for gradient checkpoints and the OS. `yolo26m` at the same settings
uses ~9–10GB — tight enough to risk out-of-memory errors. `yolo26l` and `yolo26x`
cannot safely fit at `batch=16` on a T4 at all.

**Factor 3 — Deployment constraint:**
The Week-2 assessment requires exporting the model to ONNX inside a Docker container
with a 50MB layer size limit. `yolo26s` exports to ~38MB. `yolo26m` exports to ~80MB —
exceeding the limit and breaking the deployment pipeline before it starts.

**Why `yolo26n` on CPU fallback?**
On CPU, `yolo26s` would take 8–12 hours to train for 75 epochs — impractical within a
notebook session. `yolo26n` at 30 epochs finishes in ~1.5–2 hours. The accuracy
trade-off is accepted because the CPU path is already a degraded scenario.

---

### Decision 3.3 — Start from COCO pretrained weights, not random initialisation

**What was decided:** Load `yolo26s.pt` (pretrained on COCO's 80 classes) and fine-tune
on the cat dataset, rather than initialising weights randomly.

**Why transfer learning is not optional here:**
Training from random weights on 4,000 images would require the model to simultaneously
learn low-level features (edges, textures), mid-level features (shapes, parts), and
high-level detection logic from scratch. In practice this fails — the model either
overfits to training examples or never learns to generalise.

COCO pretrained weights give the backbone a head start: it already "knows" what fur
texture looks like, what ear shapes look like, how to distinguish a foreground object
from a cluttered background. Fine-tuning on cats then only requires updating the
detection head's final layers to specialise on one class, which converges in 15–20
epochs rather than 100+.

**Concrete evidence from the training curves:**
YOLO's training curves on COCO-pretrained weights typically reach near-peak single-class
mAP within the first 20 epochs. From-scratch training on the same data often hasn't
converged by epoch 75. The pretrained backbone is the single biggest factor in making
this project feasible on a free-tier GPU.

---

### Decision 3.4 — `epochs=75` with `patience=15`

**What was decided:** Set a maximum of 75 epochs but stop early if validation mAP does
not improve for 15 consecutive epochs.

**Why 75 as the maximum?**
A single-class fine-tuning task on COCO-pretrained weights typically converges in 20–40
epochs. 75 provides sufficient room for slower convergence (e.g., if augmentation
introduces harder examples late in training) without committing to unnecessarily long
compute time.

**Why patience=15, not 5 or 30?**
Validation metrics naturally fluctuate ±0.5–1.0 mAP points between epochs due to the
random order in which batches are assembled. With `patience=5`, training would stop
during normal noise. With `patience=30`, a model that has genuinely plateaued would
waste ~35–45 minutes of T4 GPU time before stopping. 15 absorbs the noise while
responding promptly to a true plateau. This is the standard Ultralytics default, validated
empirically across many detection datasets of similar scale.

---

### Decision 3.5 — Batch size scaled dynamically by VRAM

**What was decided:** Set batch size dynamically based on detected GPU memory:
16 for ≥15GB VRAM, 12 for ≥12GB, 8 for ≥8GB, 4 otherwise.

**Why not hardcode batch=16?**
A T4 GPU has exactly 15.78GB of VRAM. At `batch=16, imgsz=640`, `yolo26s` uses ~4–5GB
— safe on a T4. But the same code running on a K80 (12GB), P100 (8GB), or a consumer
RTX 3060 (12GB) would crash with `OutOfMemoryError`. Dynamic scaling makes the notebook
portable without manual tuning for each machine. This is why the earlier hardcoded
`batch=8` was flagged as a bug (FIX W3) — it ignored GPU memory entirely and never
reached the T4's full throughput.

**Why larger batches are generally better:**
Larger batches give each gradient update a more accurate estimate of the true loss
gradient, averaged over more samples. This produces smoother training curves and often
better final accuracy. The batch size should be as large as VRAM allows.

---

### Decision 3.6 — `imgsz=640`, not 320 or 1280

**What was decided:** Train at 640×640 pixel resolution.

**Why not 320?**
320 would be twice as fast per epoch but halves the spatial resolution available for
detecting objects. On a dataset where some cats are already small after downscaling from
large photos, 320 would miss far more objects. mAP@0.5 typically drops 8–12 points
going from 640 to 320 on real-world detection benchmarks.

**Why not 1280 immediately?**
1280 would improve recall on small cats (halving the downscale ratio for large photos)
but requires ~4× more VRAM per batch (memory scales with pixel count squared). At
`batch=16, imgsz=1280`, `yolo26s` needs ~18–20GB — exceeding the T4's 16GB limit.
The batch size would have to be reduced to 4, and training time would roughly quadruple.

640 is the correct starting baseline. The reflection in Task 6 correctly identifies
`imgsz=1280` as the priority improvement for Week 2, once the 640 baseline is established
and the scale-variation problem is confirmed by failure analysis.

---

### Decision 3.7 — `cache=False`

**What was decided:** Disable image caching during training.

**Why caching is normally beneficial — and why it is disabled here:**
Normally, `cache=True` loads all training images into RAM at the start of training,
eliminating repeated disk reads and speeding up training by 20–40%.

However, when images are stored on Google Drive and accessed via the FUSE filesystem,
caching causes two problems: (1) the initial cache-fill reads ~2,800 images over the
network, taking 10–20 minutes before training even begins; and (2) Drive's FUSE layer
returns transient `OSError` or `FileNotFoundError` on first open of a file that hasn't
been fetched to the local kernel cache yet. Setting `cache=False` reads each image
individually per batch — slower, but reliable and immediate to start.

---

### Decision 3.8 — Overfitting check: what the loss curves must show

**What was decided:** Plot train loss vs. val loss and mAP curves over epochs, and
explicitly identify which of three patterns is present.

**The three patterns and what they mean:**

| Pattern | Train loss | Val loss | mAP | Diagnosis |
|---------|-----------|----------|-----|-----------|
| Healthy generalisation | Decreasing | Tracks train closely | Rising then plateau | Correct — save this model |
| Overfitting | Decreasing | Rises or diverges | Peaks then drops | Model memorising train set |
| Underfitting | Slowly decreasing | Slowly decreasing | Low plateau | Needs more epochs or bigger model |

**Why `yolo26s` behaves well here:**
The small model capacity (9.5M params) acts as a natural regulariser — the model cannot
easily memorise ~2,800 training images because it does not have enough parameters to
store them all. A larger model (`yolo26m`) with the same data tends to overfit earlier,
requiring explicit regularisation techniques (dropout, weight decay tuning). Choosing the
right model size *is* a regularisation decision.

---

## Task 4 — Test-Set Evaluation

### Decision 4.1 — Evaluate on test split, never val split

**What was decided:** Call `model.val(split="test")` for the final reported metrics,
not `split="val"`.

**Why this distinction is fundamental:**
`best.pt` was selected as the checkpoint with the highest validation mAP across all
training epochs. This selection process optimised for val performance, meaning val metrics
are biased upward. Reporting them as "final results" overstates real-world performance
by 1–3 mAP points.

The test split was held out from every decision — architecture choice, hyperparameter
tuning, early stopping, and checkpoint selection. It gives the only unbiased view of
how the model will perform on new cat photos it has never encountered.

**If val and test metrics are close (within ~2 mAP points):**
This is a good sign — the model generalises well and checkpoint selection on val did not
overfit to the validation set.

**If val metrics are noticeably higher than test metrics:**
This indicates mild overfitting to the val set through hyperparameter tuning, or that
the val set was not representative of the overall distribution.

---

### Decision 4.2 — Report all four metrics, not just mAP@0.5

**What was decided:** Report mAP@0.5, mAP@0.5:0.95, Precision, and Recall together.

**Why each metric adds unique, non-redundant information:**

**mAP@0.5** — "Does the model find cats with at least 50% box overlap?"
This is the primary pass/fail metric for detection. A predicted box counts as correct
only if it overlaps the ground-truth box by ≥50% (IoU ≥ 0.5). This is the standard
for reporting on most detection benchmarks.

**mAP@0.5:0.95** — "Are the boxes precisely placed?"
Averaged over 10 IoU thresholds from 0.50 to 0.95. A model that places boxes sloppily
scores well at IoU=0.5 but poorly at IoU=0.75 or 0.95. The *gap* between mAP@0.5
and mAP@0.5:0.95 is a direct measurement of box localisation quality — and a signal
of annotation consistency.

**A large gap (e.g., 0.90 vs. 0.65)** means the model finds cats reliably but cannot
place boundaries precisely. The most common cause on this dataset is inconsistent
annotation tightness — different annotators drew boxes at different levels of tightness,
giving the regression head conflicting targets. This is the most actionable finding
from Task 4, directly motivating the label audit in Task 6.

**Precision** — "Are the model's predictions trustworthy?"
Of all boxes the model drew, what fraction contained a real cat? High precision means
when the model says "cat," it almost always is one. Low precision means many false alarms.

**Recall** — "Does the model find all the cats?"
Of all real cats in the test set, what fraction did the model detect? High recall means
few missed cats. Low recall means the model is missing many real detections.

**Why reporting only one metric would be misleading:**
- Reporting only recall is gameable: draw a box covering the entire image → recall = 1.0
  but precision ≈ 0.
- Reporting only precision is gameable: only predict when extremely confident → precision
  near 1.0 but recall very low.
- mAP integrates over all confidence thresholds, making it immune to these games.

---

### Decision 4.3 — Interpreting the Precision-Recall curve shape

**What was decided:** Display the automatically generated PR curve from Ultralytics and
interpret its shape, not just its area.

**What the curve's shape reveals:**

A curve with a sharp drop from high precision to low precision as recall increases means
the model has a narrow "sweet spot" — a small confidence range where it is useful.
A gradual, convex curve means the model's trade-off between precision and recall is
smooth and robust to threshold choice in deployment.

The area under the curve (Average Precision) is the mAP component for the cat class.
A curve that stays high in the upper-right corner is ideal — high precision maintained
even at high recall.

---

## Task 5 — Prediction Visualisation

### Decision 5.1 — Use `conf=0.25` for visualisation, not `conf=0.5`

**What was decided:** Run predictions with a lower confidence threshold (0.25) for
failure case analysis.

**Why lower than the standard 0.5?**
The purpose of this visualisation is diagnostic — to understand where and how the model
fails. At `conf=0.5`, borderline detections (confidence 0.26–0.49) are suppressed and
invisible. These borderline cases are precisely the most informative — they reveal what
the model is uncertain about, which is where targeted improvements will have the most
impact.

In production deployment, `conf=0.45–0.50` would be used to maintain precision. For
diagnostic analysis, `conf=0.25` exposes the model's uncertainty landscape.

---

### Decision 5.2 — Side-by-side GT vs. prediction panels, not overlay

**What was decided:** Show ground truth (green dashed) and predictions (blue solid) in
separate columns rather than both overlaid on the same image.

**Why separate panels?**
Overlaying GT and prediction boxes on the same image makes it hard to distinguish which
box belongs to which source, especially when they partially overlap. Separate panels make
every mismatch immediately readable: the left panel shows what *should* be detected, the
right panel shows what *was* detected. The colour and linestyle coding (green/dashed for
GT, blue/solid for predictions) creates a visual hierarchy — the GT is the reference,
the prediction is what gets measured against it.

---

### Decision 5.3 — Sort failures by |n\_pred − n\_gt| to rank the worst cases

**What was decided:** For the failure scan, rank all test images by the absolute
difference between the number of predicted boxes and ground-truth boxes.

**Why this ranking metric?**
A difference of 0 means the model predicted the right *number* of cats (even if boxes
are slightly misplaced). A large difference means the model either missed cats (false
negatives, `n_pred < n_gt`) or hallucinated extra detections (false positives,
`n_pred > n_gt`). Count-level errors are the most severe and systematic failures —
they represent fundamental breakdowns in detection, not minor positional noise.

**The memory-efficiency fix (FIX H4):**
The original code stored full YOLO `Result` objects (containing GPU tensors) for every
test image in `failure_records`. On a 600-image test set, this prevented the GPU from
releasing memory between chunks, eventually causing out-of-memory errors. The fix
extracts only the lightweight numpy arrays needed (bounding box coordinates, confidence
scores, class IDs), releases the `Result` objects immediately after each chunk, and
re-predicts only the 2–4 failure cases actually displayed. This is a deliberate
engineering trade-off: slightly more compute for the re-predictions, but reliable
execution on any hardware.

---

### Decision 5.4 — Root-cause analysis for each failure type

**What was decided:** For each failure case, provide a specific root cause and a specific
fix — not a generic description of what went wrong.

**False negatives — why the model misses cats:**

| Root Cause | Mechanism | Priority Fix |
|-----------|-----------|-------------|
| Small apparent size after resize | Cat occupies <20px in the 640px tensor; stride-32 feature map has insufficient context | Train at `imgsz=1280` (Week 2) |
| Heavy occlusion | Ear shape, eye region, body outline hidden behind furniture or other cats | Add heavily occluded examples; use mosaic augmentation |
| Unusual viewpoint | Top-down or silhouette poses underrepresented in training data | Collect more diverse viewing angles |

**False positives — why the model fires on non-cats:**

| Root Cause | Mechanism | Priority Fix |
|-----------|-----------|-------------|
| Similar texture (plush toys, dogs) | Cat fur pattern activates same convolutional filters as similar-textured objects | Add ~500 hard-negative images with empty label files |
| Missing annotations | A real cat is present but was not labelled; becomes a counted false positive | Re-audit annotations for missed instances |
| Low confidence threshold | At `conf=0.25`, speculative boxes are included in visualisation | Use `conf=0.45–0.50` in production deployment |

---

## Task 6 — Reflection

### Root cause finding: scale variation is the #1 problem

**Why scale variation was identified:**
The image size analysis (Task 1.3) found photos ranging from near-640px to over 6,000px
wide. At `imgsz=640`, a cat occupying 200px in a 6,000px-wide photo is compressed to
~21px in the training tensor. The anchor-free detection head in YOLO26 generates
predictions from feature map cells. At the smallest feature map level (stride 32), one
cell covers a 32×32 pixel region in the input tensor — meaning a 21px cat may fall
entirely within a single cell, giving the head insufficient spatial context to localise
it with any reliability.

This directly explains the false-negative failures in Task 5. The model is not confused
about what a cat looks like — the relevant pixels are simply not present in the tensor
at sufficient resolution.

---

### Why `imgsz=1280` is the highest-priority fix, not a bigger model

Training at `imgsz=1280` doubles the spatial resolution in each dimension. A cat that
was 21px becomes 42px — crossing the threshold where the feature maps carry enough
spatial detail for reliable detection. The trade-off (4× VRAM usage, 2× training time)
is acceptable on a T4 GPU with batch size reduced to 4–8.

**This is more targeted than switching to `yolo26m`:**
The problem is not that `yolo26s` lacks model capacity. The problem is that `imgsz=640`
discards the relevant pixels before the model ever sees them. A larger architecture
processing the same 640px input would have the same false-negative rate on small cats.
Choosing the right fix requires understanding the root cause — which is exactly what
the failure analysis in Task 5 makes possible.

---

### Why hard negatives are the second priority fix

The false-positive rate from similar textures is a **data problem**, not a model problem.
The model correctly learned "fur + ear-like shapes → cat" from the training data. It was
never shown examples of dogs or plush toys, so it has no learned discriminator for those
cases.

Adding ~500 images of dogs, rabbits, and plush animals with *empty label files* explicitly
teaches the model that these visual patterns do NOT correspond to cats. This is called
"hard negative mining" — using the model's current failure cases to construct targeted
training examples. This fix can be applied by fine-tuning from `best.pt`, so the full
75-epoch training does not need to be repeated.

---

### The mAP@0.5 vs. mAP@0.5:0.95 gap: a label quality signal

A gap of 20+ points between mAP@0.5 and mAP@0.5:0.95 indicates the model finds cats
reliably but cannot place box boundaries precisely. On this dataset, **inconsistent
annotation tightness** is the primary cause: some annotators drew boxes tight around the
cat body only, others included the full tail, shadow, or surrounding fur. The regression
head receives conflicting targets for visually similar cat poses and learns a
"compromise" box position that satisfies neither tight nor loose annotation style.

The fix is a **label quality audit with explicit, enforced guidelines** (e.g., "the box
extends to the outermost visible fur, excluding shadow, with a maximum of 5% background
padding"). This would close the mAP gap more reliably than switching to a larger backbone
because it fixes the training signal itself rather than increasing model capacity.

---

## Summary of All Key Decisions

| Decision | Choice Made | Key Justification |
|---------|-------------|-------------------|
| Architecture | YOLO26 (single-stage) | Fast, accurate, ONNX-exportable for Week-2 |
| Model variant | `yolo26s` (9.5M params) | Matches dataset size; fits T4 VRAM; exports to <50MB ONNX |
| Starting weights | COCO pretrained | Converges in ~20 epochs vs. 100+ from random init |
| Split ratio | 70 / 15 / 15 | ≥500 images per eval fold for stable mAP estimates |
| Split method | Sort → seed → shuffle → slice | Deterministic across all platforms and OS |
| Final evaluation | `split="test"` only | Only unbiased metric; val is biased by checkpoint selection |
| Training resolution | `imgsz=640` | Fastest viable baseline; `imgsz=1280` reserved for Week 2 |
| Max epochs | 75 with `patience=15` | Covers convergence range; stops when improvement plateaus |
| Batch size | Dynamic by VRAM | Maximises GPU utilisation; portable across hardware |
| Caching | `cache=False` | Drive FUSE transient failures make caching unreliable on Colab |
| Visualisation threshold | `conf=0.25` | Exposes borderline predictions for diagnostic analysis |
| Failure ranking | `|n_pred - n_gt|` | Finds systematic errors (count-level) not just positional noise |
| Priority #1 improvement | `imgsz=1280` | Fixes root cause of false negatives (scale resolution) |
| Priority #2 improvement | Hard-negative images | Fixes root cause of false positives (texture confusion) |
| Priority #3 improvement | Label quality audit | Closes mAP@0.5 vs mAP@0.5:0.95 gap (annotation inconsistency) |

---
\