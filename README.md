# Indian Sign Language (ISL) Alphabet Classifier

A PyTorch-based image classification and real-time webcam recognition tool for the 26 Indian Sign Language (A–Z) alphabets, powered by **MobileNetV2** and **MediaPipe Hand Landmarker**.

## Features

- **Data Validation (`clean`)**: Scans dataset folders for corrupt images, exact MD5 duplicates, image dimensions/modes, and class imbalance.
- **Leak-Free Training (`train`)**: Fine-tunes a pretrained MobileNetV2 model using a timestamp-ordered 80/20 train/validation split with a 15-frame gap to prevent near-duplicate leakage.
- **Evaluation (`eval`)**: Generates a full classification report, top confused letter pairs, and a validation confusion matrix (`confusion_matrix.png`).
- **Real-Time Webcam Inference (`webcam`)**: Detects up to 2 hands via MediaPipe, renders the hand skeleton over a grayscale frame, and predicts letters live with 8-frame temporal smoothing.

## Project Structure

Place your dataset folders (`A` through `Z`) in the same directory as the script:

```text
├── indian sign language.py
├── A/
│   ├── Image_...jpg
├── B/
...
├── Z/
├── sign_model.pt          # Generated after training
├── training_curves.png    # Generated after training
├── confusion_matrix.png   # Generated after evaluation
└── hand_landmarker.task   # Auto-downloaded on first webcam run
```

## Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/Aaronrathan/indian-sign-language-classifier.git](https://github.com/Aaronrathan/indian-sign-language-classifier.git)
   cd indian-sign-language-classifier
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the script with one of the four modes (`clean`, `train`, `eval`, or `webcam`):

```bash
# 1. Inspect the dataset for corrupt files, duplicates, and class balance
python "indian sign language.py" clean

# 2. Train the MobileNetV2 model (saves sign_model.pt & training_curves.png)
python "indian sign language.py" train

# 3. Evaluate on the validation split (saves confusion_matrix.png)
python "indian sign language.py" eval

# 4. Launch real-time webcam prediction (press 'q' to quit)
python "indian sign language.py" webcam
```

## Model & Training Details

| Parameter | Value |
| :--- | :--- |
| **Backbone** | MobileNetV2 (`IMAGENET1K_V1` pretrained) |
| **Input Size** | 224 × 224 RGB |
| **Epochs / Batch Size** | 3 epochs / 32 |
| **Optimizer / LR** | Adam (`lr=1e-3`) with StepLR (`step_size=5, gamma=0.5`) |
| **Augmentations** | Random rotation (±10°), color jitter, random affine (no horizontal flip) |
| **Confidence Threshold** | `0.6` (with 8-frame majority-vote smoothing in webcam mode) |

## Notes

- If webcam predictions appear mirrored, set `flip = True` inside the `webcam()` function.
- `hand_landmarker.task` is automatically downloaded from Google's MediaPipe storage the first time you run `webcam` mode.
