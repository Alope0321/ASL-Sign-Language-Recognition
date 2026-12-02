# README: Improved Model (Fine-Tuned MobileNetV2)

**Project:** Machine Learning Term Project, *Learning for Breaking Barriers*
**Topic:** ASL alphabet image recognition (reducing a communication barrier)
**Author of this section:** James Sanchez
**Notebook:** Improved_Model.ipynb

> This README covers the improved model. The baseline model has its own section by Adrian. Both models were trained and tested on the same split (`split.csv`) so they can be compared fairly.

---

## 1. Overview

- **Task:** supervised multi-class image classification. Input: an image of a hand sign. Output: one of 26 letters (A to Z).
- **Improved model:** MobileNetV2 pretrained on ImageNet, fine-tuned for the 26 ASL letters.
- **Comparison:** the improved model is compared with the baseline on the same held-out test set (1,631 images).

---

## 2. Environment

- **Platform:** Google Colab with a **GPU** runtime (Runtime > Change runtime type > select a GPU). Any available GPU works; the reported results were produced on a T4.
- **Python:** 3.13 (the version Colab provided when the notebook was run)
- **Google Drive:** mounted in the notebook. All saved files go to `My Drive/asl_project`.
- **Internet access** is needed to download the dataset and the pretrained MobileNetV2 weights.

---

## 3. Dependencies

Libraries used (Colab's default versions, recorded with `pip list` on Nov 29, 2026):

| Library | Version |
|---|---|
| tensorflow (with its Keras) | 2.21.0 |
| datasets (Hugging Face) | 4.8.5 |
| scikit-learn | 1.6.1 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| matplotlib | 3.10.0 |

If `datasets` is not installed, run `!pip install datasets` in a cell before the first import.

---

## 4. Data access

- **Source:** Hugging Face dataset `Marxulia/asl_sign_languages_alphabets_v03`
- **Size:** 10,873 images, 26 classes (about 380 to 420 images per letter)
- **How to get it:** the notebook downloads it automatically with `load_dataset("Marxulia/asl_sign_languages_alphabets_v03", split="train")` (about 74 MB). No manual download is needed.
- **Known limitations:**
  - Image sizes vary (widths about 119 to 588 px, heights 117 to 641 px), so all images are resized to 224x224, which distorts the aspect ratio of non-square images.
  - The dataset mixes photographs and pen-style drawings.
  - Backgrounds and signers appear to repeat across images, so a random split can put similar recording setups in both training and test sets. Test accuracy may overstate performance on a new signer or background.
  - The dataset has no signer or demographic information, so performance cannot be compared across signers.

---

## 5. Steps to reproduce the main results

1. Open the notebook in Google Colab and set the runtime to a **GPU** (any available GPU works).
2. Run the cells **in order**. Each stage uses variables from the stages before it.

| Stage | What it does |
|---|---|
| Setup | Imports libraries, checks for the GPU, mounts Google Drive, creates `asl_project` |
| Load data | Downloads the dataset from Hugging Face and prints its size and columns |
| Preprocess | Converts images to RGB, resizes to 224x224, removes exact duplicates (identical pixels after resizing; 0 were found) |
| EDA | Plots images per letter, a grid of sample images, and the histogram of original image widths |
| Split | Stratified 70/15/15 train/validation/test split with `random_state=42` (7,611 / 1,631 / 1,631). Saved to Drive as `split.csv` |
| Batching | Builds batches of 32 for each split; only the training set is shuffled |
| Build model | Augmentation, rescaling to [-1, 1], frozen MobileNetV2, global average pooling, dropout 0.3, Dense(26, softmax) |
| Stage 1 | Trains only the new final layer: Adam, learning rate 0.001, up to 10 epochs, early stopping on validation accuracy (patience 3, restore best weights) |
| Stage 2 | Fine-tunes the last N layers of MobileNetV2 (BatchNorm layers kept frozen), up to 15 epochs with early stopping. Tries learning rate {0.0001, 0.00001} x unfrozen layers {30, 60}. The best setting by **validation** accuracy is kept (0.0001 with 30 layers) |
| Test evaluation | Loads the best weights and scores the test set once: accuracy, macro F1, per-letter report |
| Save results | Writes test predictions and the trained model to Drive |
| Error analysis | Confusion matrix and top confusions, grid of all misclassified images, per-letter accuracy chart, drawings-versus-photos accuracy (drawings flagged by a mean-color-saturation threshold of 0.03) |
| Baseline comparison | Reads the baseline's predictions and builds the comparison table (see below) |

### Baseline comparison step

- Put the baseline's predictions file in `asl_project` and name it `predictions_baseline.csv`. It needs columns `image_id`, `true_label`, `predicted_label` for the same 1,631 test images.
- The baseline file stores labels as numbers (0 to 25). The notebook converts them to letters (A to Z) before comparing.
- The notebook checks that the row count, image IDs and true labels match before computing accuracy and macro F1 for both models.

### Reproducibility notes

- The split and the seed are fixed, so the split is identical on every run.
- Neural-network training on a GPU is not exactly repeatable. Two full runs gave test accuracy of 98.53% and 98.47%, so expect results to differ by a fraction of a point, and individual error counts and weakest letters can shift between runs.
- Approximate run time (on a T4 GPU; other GPUs may be faster or slower): under 20 minutes.

---

## 6. Expected results (final run)

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Baseline | 0.0466 | 0.0192 |
| MobileNetV2 (fine-tuned) | 0.9847 | 0.9846 |

Best setting: learning rate 0.0001, last 30 layers unfrozen (validation accuracy 0.9902).

---

## 7. Output files (saved in `asl_project`)

| File | Contents |
|---|---|
| `split.csv` | Image ID, train/val/test assignment, and label for every image |
| `hyperparameter_results.csv` | Validation accuracy for each setting tried |
| `predictions_mobilenetv2.csv` | Improved model's predictions on the test set |
| `predictions_baseline.csv` | Baseline's predictions on the test set (provided by [PARTNER NAME]) |
| `model_comparison.csv` | Accuracy and macro F1 for both models |
| `stage1.weights.h5`, `best.weights.h5` | Saved weights after stage 1 and the best fine-tuned weights |
| `mobilenetv2_asl.keras` | The full trained model |
| `confusion_matrix.png`, `per_letter_accuracy.png`, `misclassified.png` | Error-analysis figures |
