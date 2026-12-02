# README: Baseline Model (SGDClassifier)

## 1. Overview

- **Task:** ASL alphabet image classifiacation
- **Input:** An image of a hand showing an ASL sign
- **Output:** One of the 26 letters (A to Z)
- **Baseline Model:** SGDClassifier, a linear classification model
- **Purpose:** Establish a baseline result to compare against the improved model

## 2. Environment

- Platform: Google Colab
- Language: Python
- Libraries: NumPy, Pandas, Scikit-learn, PIL, Matplotlib

## 3. Dataset and Preprocessing

- Dataset: Marxulia/asl_sign_languages_alphabets_v03
- Total images: 10,873
- Number of classes: 26
- Images were converted to RGB
- Images were resized to 32x32 pixels
- Images were flattened into 3,072 numberical features

## 4. Training and Testing

- Model: SGDClassifier
- Random State: 42
- Training images: 7,611
- Testing images: 1,631
- The shared split file (split.csv) was used to ensure a fair comparison
- The model was trained using the training images and evaluated using the held-out test images

## 5. Results

- Test Accuracy: 4.66%
- Macro F1 score: 0.0192
- Correct predictions: 76 out of 1,631

## 6. Output Files
- baseline_predictions.csv: Contains the image IDs, actual labels, and predicted labels for the 1,631 test images. 
