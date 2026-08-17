# CNN Quality Check

An end-to-end deep learning based visual quality inspection system for detecting defective bottles and classifying the type of defect.

The project uses a two-stage computer vision pipeline:

1. **Anomaly Detection** — determines whether a bottle is normal or defective.
2. **Defect Classification** — if defective, identifies the type of defect.

The system uses **ResNet18 transfer learning**, feature-space anomaly detection, nearest-neighbor comparison, and supervised defect classification.

---

## Project Overview

Industrial quality inspection requires identifying defective products before they reach customers.

Traditional inspection systems can depend heavily on manually designed rules or human inspection. This project explores a deep learning based approach where a model learns the visual characteristics of normal products and detects deviations from them.

The final system follows:

```text
                         INPUT IMAGE
                              |
                              v
                    +-------------------+
                    |      MODEL 1      |
                    |  Anomaly Detection|
                    +---------+---------+
                              |
                    +---------+---------+
                    |                   |
                   GOOD              DEFECT
                    |                   |
                    v                   v
                 ACCEPT          +-------------+
                                 |   MODEL 2   |
                                 | Classification|
                                 +------+------+
                                        |
                         +--------------+--------------+
                         |              |              |
                         v              v              v
                   broken_large   broken_small   contamination
```

---

# Objectives

The main objectives of this project are:

- Inspect bottle images automatically.
- Learn the visual representation of normal bottles.
- Detect whether a new bottle is normal or anomalous.
- Classify defective bottles into different defect categories.
- Explore preprocessing and image tensor conversion.
- Understand CNN-based feature extraction.
- Experiment with an autoencoder-based anomaly detection approach.
- Compare feature-space anomaly detection methods.
- Use transfer learning with ResNet18.
- Build an end-to-end inference pipeline.
- Evaluate the system using ROC-AUC, precision, recall, F1-score and confusion matrices.

---

# Dataset

The project uses the bottle category from the **MVTec AD dataset**.

The dataset contains normal and defective bottle images with several defect categories.

The defect categories used in this project are:

```text
broken_large
broken_small
contamination
```

The normal training images are stored separately from the defective test images.

A simplified structure is:

```text
Raw_data/
└── bottle/
    ├── train/
    │   └── good/
    │
    ├── test/
    │   ├── good/
    │   ├── broken_large/
    │   ├── broken_small/
    │   └── contamination/
    │
    └── ground_truth/
        ├── broken_large/
        ├── broken_small/
        └── contamination/
```

### Ground Truth

The `ground_truth` directory contains defect masks corresponding to defective images.

These masks were **not used for the current classification pipeline**.

They can be used in a future extension of this project for:

- defect localization
- segmentation
- highlighting the defective region

---

# Project Development

The project was developed progressively rather than immediately jumping to a final architecture.

The main stages were:

```text
Image inspection
      ↓
Preprocessing
      ↓
Tensor conversion
      ↓
Data loading
      ↓
Autoencoder experiment
      ↓
ResNet18 feature extraction
      ↓
Feature-space anomaly detection
      ↓
Mean-distance experiment
      ↓
Nearest-neighbor experiment
      ↓
ROC-AUC comparison
      ↓
Threshold selection
      ↓
Defect classification
      ↓
ResNet18 fine-tuning
      ↓
Final two-stage pipeline
```

---

# 1. Image Inspection

Before training any model, the images were inspected to understand their properties.

The inspection included:

- Number of images
- Image dimensions
- Image format
- Image mode
- Number of channels
- Class distribution

Example:

```text
Image mode: RGB
Image size: (900, 900)
Image format: PNG
Image channels: R, G, B
```

This step is important because deep learning models require images to be converted into numerical tensors before they can be processed.

---

# 2. Image Preprocessing

The original images were large RGB images.

They were transformed into tensors suitable for neural networks.

The preprocessing pipeline included:

```text
Original Image
      ↓
Resize
      ↓
Crop / preprocessing
      ↓
Convert to Tensor
      ↓
Normalize
      ↓
CNN
```

For ResNet18, the preprocessing expected by the pretrained ImageNet model was used.

The standard ImageNet normalization was:

```text
Mean:
[0.485, 0.456, 0.406]

Std:
[0.229, 0.224, 0.225]
```

---

# 3. Tensor Representation

A batch of images was represented as:

```text
[batch_size, channels, height, width]
```

For example:

```text
torch.Size([16, 3, 224, 224])
```

This means:

```text
16    → images in the batch
3     → RGB channels
224   → image height
224   → image width
```

The labels were stored separately by the dataset loader.

Example:

```text
X shape:
[16, 3, 224, 224]

y shape:
[16]
```

---

# 4. Data Loading

PyTorch `DataLoader` was used to:

- load images in batches
- shuffle training data
- provide tensors to the model
- provide corresponding labels

The training loader uses shuffling so that batches are not always dominated by one class.

---

# 5. Initial Autoencoder Approach

The first anomaly detection approach used a convolutional autoencoder.

The basic architecture was:

```text
Input Image
     ↓
 Encoder
     ↓
 Bottleneck
     ↓
 Decoder
     ↓
Reconstructed Image
```

The model was trained to reconstruct normal images.

The idea was:

```text
Normal image
     ↓
Autoencoder
     ↓
Good reconstruction
     ↓
Low reconstruction error
```

while:

```text
Defective image
     ↓
Autoencoder
     ↓
Poorer reconstruction
     ↓
Higher reconstruction error
```

The reconstruction error was used as the anomaly score.

---

# 6. Autoencoder Results

The autoencoder successfully trained and produced low reconstruction losses.

However, when reconstruction errors were compared between normal and defective images, there was considerable overlap.

This indicated that reconstruction error alone was not providing sufficiently strong separation between the two groups.

Therefore, instead of continuously increasing the autoencoder complexity, the project moved to a pretrained CNN feature representation.

This was an important design decision:

> A model can reconstruct images well without necessarily producing a useful anomaly score for defect detection.

---

# 7. ResNet18 Feature Extraction

The next approach used a pretrained ResNet18 model.

Instead of using ResNet18 directly as an ImageNet classifier, the final classification layer was removed:

```text
ResNet18

Image
  ↓
Convolutional layers
  ↓
Residual blocks
  ↓
Feature representation
  ↓
512-dimensional vector
```

The classifier was replaced with:

```python
model.fc = nn.Identity()
```

This converted ResNet18 into a feature extractor.

The resulting representation for each image was:

```text
512-dimensional feature vector
```

---

# 8. Normal Feature Bank

The normal training images were passed through ResNet18.

The project used the **209 good training images** to construct the normal feature bank.

The resulting structure was approximately:

```text
209 images × 512 features
```

```text
[209, 512]
```

These vectors represent the visual feature space of normal bottles.

The feature vectors were saved for later inference.

---

# 9. Mean Feature Experiment

The first ResNet-based anomaly score was calculated by measuring the distance between a test image's feature vector and the mean feature vector of the normal images.

Conceptually:

```text
Normal feature vectors
       ↓
Calculate mean
       ↓
Normal reference point
       ↓
Distance from test image
       ↓
Anomaly score
```

The initial results showed good separation but some overlap remained.

---

# 10. Nearest-Neighbor Anomaly Detection

Instead of representing all normal bottles with a single mean feature vector, the project then treated the normal images as a collection of reference examples.

For a new image:

```text
Test image
    ↓
ResNet18
    ↓
512-dimensional feature
    ↓
Distance to every GOOD feature
    ↓
Take minimum distance
    ↓
Anomaly score
```

Mathematically:

```text
Anomaly Score =
minimum distance(test_feature, good_feature_i)
```

This allows a test image to be compared with the closest known normal example instead of only comparing it to the center of the normal distribution.

---

# 11. Mean Distance vs Nearest Neighbor

The two approaches were compared using ROC-AUC.

| Method | ROC-AUC |
|---|---:|
| Mean feature distance | 0.974603 |
| Nearest-neighbor distance | **0.991270** |

The nearest-neighbor approach performed better.

Therefore, it was selected as the final anomaly scoring method.

---

# 12. ROC-AUC

ROC-AUC was used to evaluate how well the anomaly scores ranked defective images above normal images.

The final nearest-neighbor approach achieved:

```text
ROC-AUC = 0.991270
```

A ROC-AUC value closer to 1 indicates stronger ranking/separation between the classes.

Important:

> ROC-AUC is not the same as accuracy.

It evaluates the ranking performance of the anomaly scores across possible thresholds.

---

# 13. Threshold Selection

After selecting nearest-neighbor anomaly scoring, a threshold was required to convert the continuous anomaly score into a binary prediction.

The selected development threshold was:

```text
Threshold = 4.004798
```

The decision rule is:

```text
score < 4.004798
        ↓
      GOOD

score >= 4.004798
        ↓
      DEFECT
```

The development results were:

```text
F1-score: 0.984127
Accuracy: approximately 98%
```

Confusion matrix:

```text
                 Predicted
              GOOD    DEFECT

Actual GOOD     19       1
Actual DEFECT    1      62
```

Therefore:

```text
True Negative  = 19
False Positive = 1
False Negative = 1
True Positive  = 62
```

### Important evaluation limitation

The threshold was selected using the available evaluation images.

Therefore, these values should be treated as **development results**, rather than an unbiased final production benchmark.

A larger independent validation/test dataset would be required for a stronger final performance estimate.

---

# 14. Model 1 — Final Anomaly Detector

The final first-stage detector is:

```text
Input image
     ↓
ResNet18
     ↓
512-dimensional feature
     ↓
Distance to 209 normal feature vectors
     ↓
Minimum distance
     ↓
Threshold
     ↓
GOOD / DEFECT
```

---

# 15. Model 2 — Defect Classification

After Model 1 determines that an image is defective, the image is passed to Model 2.

Model 2 is a supervised three-class classifier.

The classes are:

```text
0 → broken_large
1 → broken_small
2 → contamination
```

The architecture is:

```text
Image
  ↓
Pretrained ResNet18
  ↓
Fine-tuned final ResNet block
  ↓
512-dimensional representation
  ↓
Linear classifier
  ↓
3 classes
```

---

# 16. Transfer Learning

Instead of training ResNet18 from scratch, pretrained ImageNet weights were used.

Initially, the entire backbone was frozen and only the final classifier was trained.

This produced:

```text
Validation accuracy = 84.62%
```

The main weakness was the `broken_large` class.

The model was then improved by fine-tuning the final ResNet block (`layer4`).

---

# 17. Fine-Tuning Model 2

The improved architecture was:

```text
ResNet18
│
├── Early layers     → frozen
├── Middle layers    → frozen
├── layer4           → trainable
└── classifier       → trainable
```

This allows the deeper visual representations to adapt specifically to bottle defects while retaining the useful features learned from ImageNet.

---

# 18. Model 2 Results

The best validation accuracy after fine-tuning was:

```text
92.31%
```

Validation classification report:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| broken_large | 1.00 | 0.75 | 0.86 |
| broken_small | 0.83 | 1.00 | 0.91 |
| contamination | 1.00 | 1.00 | 1.00 |
| **Macro Avg** | **0.94** | **0.92** | **0.92** |

Confusion matrix:

```text
                 Predicted
              Large Small Contam

Actual Large     3     1     0
Actual Small     0     5     0
Actual Contam    0     0     4
```

Only one validation image was misclassified:

```text
broken_large → broken_small
```

---

# 19. Small Dataset Limitation

The labeled defect dataset is small.

The Model 2 experiment used:

```text
50 training images
13 validation images
```

Therefore, the validation results can vary significantly depending on the split.

For example, a single correctly or incorrectly classified image can noticeably change the reported percentage.

Data augmentation and transfer learning were used to improve the learning process, but augmentation does not create genuinely independent samples.

Therefore:

> The Model 2 result should be interpreted as a promising proof of concept rather than a statistically conclusive industrial benchmark.

A larger labeled dataset would be required for production deployment.

---

# 20. Final Two-Stage Pipeline

The completed system is:

```text
                         INPUT IMAGE
                              |
                              v
                    +-------------------+
                    |      MODEL 1      |
                    | ResNet18 Features |
                    | + Nearest Neighbor|
                    +---------+---------+
                              |
                    +---------+---------+
                    |                   |
                  GOOD               DEFECT
                    |                   |
                    v                   v
                 ACCEPT          +-------------+
                                 |   MODEL 2   |
                                 | Fine-tuned  |
                                 |  ResNet18   |
                                 +------+------+
                                        |
                         +--------------+--------------+
                         |              |              |
                         v              v              v
                   broken_large   broken_small   contamination
```

---

# 21. End-to-End Prediction

The final `pred.py` script accepts an image path from the command line.

Example:

```bash
python src/pred.py "Raw_data/bottle/google_test/google_test.png"
```

The system performs:

```text
Image
 ↓
Model 1 anomaly detection
 ↓
If GOOD → stop
 ↓
If DEFECT
 ↓
Model 2 classification
 ↓
Return defect type + confidence
```

Example output:

```text
========================================
MODEL 1 — ANOMALY DETECTION
========================================

Image: google_test.png
Anomaly score: 6.966062
Threshold: 4.004798
Status: DEFECT


========================================
MODEL 2 — DEFECT CLASSIFICATION
========================================

Defect type: broken_small
Confidence: 63.33%


========================================
FINAL QUALITY INSPECTION RESULT
========================================

Status: DEFECT
Defect: broken_small
Confidence: 63.33%
```

---

# 22. Project Structure

```text
CNN_Quality_Check/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── feature_stats/
│   └── anomaly_results/
│
├── models/
│
├── Raw_data/
│   └── bottle/
│
├── screenshots/
│   ├── good_prediction.png
│   └── defect_prediction.png
│
└── src/
    ├── ana_score.py
    ├── data_load.py
    ├── data_set.py
    ├── data_tensor.py
    ├── eval.py
    ├── feature_ext.py
    ├── inspect_data.py
    ├── model1.py
    ├── model2_train.py
    ├── pred.py
    ├── stats.py
    ├── threshold.py
    └── train.py
```

Some scripts represent intermediate experiments during development, while the core final pipeline consists of:

```text
feature_ext.py
ana_score.py
threshold.py
model2_train.py
pred.py
```

---

# 23. Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd CNN_Quality_Check
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 24. Running the Project

## Feature Extraction

Extract ResNet18 features from the normal training images:

```bash
python src/feature_ext.py
```

---

## Anomaly Scoring

Run anomaly scoring:

```bash
python src/ana_score.py
```

---

## Threshold Evaluation

Find the operating threshold:

```bash
python src/threshold.py
```

---

## Train Model 2

Train the defect classifier:

```bash
python src/model2_train.py
```

---

## Predict a New Image

```bash
python src/pred.py "path/to/image.png"
```

Example:

```powershell
python src\pred.py "Raw_data\bottle\google_test\google_test.png"
```

---

# 25. Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- Transfer Learning
- Convolutional Neural Networks
- Computer Vision
- Anomaly Detection
- Nearest-Neighbor Feature Distance
- Supervised Classification
- Scikit-learn
- NumPy
- Pillow

---

# 26. Key Concepts Demonstrated

This project demonstrates practical understanding of:

- Image preprocessing
- Image tensors
- Batch processing
- Data loaders
- CNNs
- Convolutional autoencoders
- Reconstruction error
- Feature extraction
- Feature vectors
- Transfer learning
- ResNet18
- Pretrained models
- Feature-space anomaly detection
- Nearest-neighbor search
- ROC-AUC
- Threshold selection
- Confusion matrices
- Precision
- Recall
- F1-score
- Fine-tuning
- Multi-class classification
- End-to-end inference

---

# 27. Limitations

The current project has several limitations:

1. The labeled defect dataset is small.
2. Model 2 validation contains only 13 images.
3. The threshold for Model 1 was selected using the available evaluation data.
4. The external Google image experiment may experience domain shift.
5. The model has not been tested across different cameras, lighting conditions, backgrounds or production environments.
6. Ground-truth masks are not currently used for localization.
7. No production deployment or real-time camera pipeline is currently implemented.

Therefore, the project should be considered a **proof-of-concept quality inspection system**, rather than a production-ready industrial inspection solution.

---

# 28. Future Improvements

Possible future extensions include:

### Defect Localization

Use the MVTec ground-truth masks to identify where the defect occurs.

```text
Image
 ↓
Defect detection
 ↓
Defect classification
 ↓
Defect localization
 ↓
Highlighted defect region
```

### Larger Dataset

Collect more labeled images for each defect class.

### Fine-Tuning

Experiment with additional ResNet layers and other architectures.

### Data Augmentation

Develop domain-specific augmentation strategies.

### Real-Time Inspection

Integrate the model with a camera and production-line system.

### API Deployment

Expose the model through FastAPI.

### Containerization

Package the inference system using Docker.

### Cloud Deployment

Deploy the model/API to a cloud environment.

### MLOps

Add:

- model versioning
- experiment tracking
- automated testing
- monitoring
- model deployment pipelines

---

# 29. Conclusion

This project developed a two-stage deep learning based bottle quality inspection system.

The first stage uses pretrained ResNet18 feature representations and nearest-neighbor anomaly detection to distinguish normal bottles from defective bottles. The approach achieved a development ROC-AUC of **0.9913**.

The second stage uses a fine-tuned ResNet18 classifier to identify the type of defect among `broken_large`, `broken_small`, and `contamination`. The best observed validation accuracy was **92.31%**.

The project also demonstrates an important practical machine learning principle: model performance must be interpreted together with dataset size, validation methodology and domain limitations.

The current system provides a foundation that can later be extended toward defect localization, API deployment, Dockerization, cloud deployment and MLOps.