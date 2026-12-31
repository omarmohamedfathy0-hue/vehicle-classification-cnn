# Vehicle classification from scratch

Can a CNN learn vehicle categories from scratch? The network takes 224 × 224 inputs and learns progressively wider features with four convolutional stages. A prediction gallery makes common confusions visible.

[Open the notebook](experiment.ipynb) · [Get the dataset on Kaggle](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification)

## Current evaluation · December 31, 2026

The deployed seven-class **MobileNetV3 Small plus multinomial logistic regression baseline** scored **788/802 (98.25%)**, with macro F1 **0.9820**, on its reconstructed held-out test set. **These are baseline results, not results for the original CNN below.** The baseline uses approximately 70%/15%/15% training, validation and test splits, while the notebook below specifies 60%/20%/20%.

No exact RGB overlap remained under the baseline deduplication rules. These checks do not guarantee separation by vehicle or capture session, and the test set was previously evaluated. The original CNN checkpoint and full training remain unavailable or incomplete.

[Evaluation details and limitations](reports/current-evaluation/EVALUATION.md) · [Aggregate metrics](reports/current-evaluation/evaluation.json)

## Experiment record

This version combines the local vehicle classifier and its Kaggle drafts. The source notebooks contain no completed held-out evaluation of the original CNN. Its full-dataset accuracy remains unverified; the separate deployed MobileNet baseline has the current held-out evaluation above.

The consolidated notebook restores the missing data loaders, isolates training augmentation and infers the output width from the class folders. It exports per-class counts for inspecting errors even when class sizes vary.

## How it works

| Stage | Design |
| --- | --- |
| Partition | Split each class into approximately 60% training, 20% validation and 20% testing. Seed 42 fixes the assignment. Each image index occurs in exactly one split. |
| Images | Apply random resized crops, flips, rotation and color jitter to training images. For evaluation, resize the short edge to 256 and take a 224 × 224 center crop. |
| Network | Four convolution and pooling stages with 32, 64, 128 and 256 channels, followed by dense layers of width 512 and 256 |
| Optimization | Adam at 0.001 with cross-entropy loss and 50% dropout in both hidden layers. |
| Run | 25 epochs with a batch size of 32 and seed 42 |

## Run locally

Use Python 3.11 or 3.12 in a fresh virtual environment. From the repository root, install the dependencies and open the notebook.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab experiment.ipynb
```

Download the linked dataset under its source terms and extract it into `data/`. The default `DATA_DIR` is `data/Vehicles`. Change it if the extracted folder is elsewhere. Supply at least two class folders with at least three images per class.

```text
data/Vehicles/
    <vehicle-category-1>/
    <vehicle-category-2>/
    ...
```

Run the cells in order. On Kaggle, import the notebook and attach the linked dataset. The notebook checks both common Kaggle mount paths. For a short first run, set `EPOCHS = 1` and use a small copy of the dataset with every class represented. A GPU is recommended for the full run.

## Results from a new run

The notebook writes to `artifacts/vehicle-classification-cnn/`. Change `OUT` before each run to keep earlier artifacts.

| File | Contents |
| --- | --- |
| `best.pt` | Model state, label order and selected epoch |
| `history.json` | Training and validation losses and accuracy fractions by epoch |
| `metrics.json` | Selected epoch, validation accuracy and held-out test results |
| `confusion.csv` | Counts by actual class in rows and predicted class in columns |

## Limits and next experiment

A random image split can put similar views of a single vehicle in multiple partitions. A future split by vehicle identity or capture session would test generalization to new vehicles.

The repository contains code and documentation. Dataset files and trained weights are not distributed in this repository.

## Offline test

After installing the notebook dependencies, run `python smoke_test.py` from the repository root. The test generates small images in a temporary directory, trains for one CPU epoch, restores the best checkpoint and checks the split boundaries, loss, class order and confusion matrix. It requires no downloads and measures pipeline behavior only.
