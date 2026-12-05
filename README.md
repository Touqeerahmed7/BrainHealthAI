# Brain Tumor Detection and Segmentation

An interactive deep-learning application for brain MRI analysis. The project combines tumor-presence detection, four-class tumor classification, and tumor-region segmentation in a Streamlit interface.

> **Medical disclaimer:** This project is for educational and research purposes only. It is not validated for clinical use and must not be used as a substitute for professional diagnosis.

## Features
- Steps
- Upload a brain MRI image in JPG, JPEG, or PNG format.
- Detect whether an MRI scan contains a tumor.
- Classify the scan into:
  - Glioma tumor
  - Meningioma tumor
  - No tumor
  - Pituitary tumor
- Generate a predicted tumor mask and overlay it on tumor-classified images.
- Run all deployed models directly from the Streamlit app.

## System Architecture

```text
MRI image
    |
    +--> Tumor detection model --> No Tumor / Tumor
    |
    +--> VGG16 tumor classifier --> Glioma / Meningioma / No Tumor / Pituitary
                                         |
                                         +--> If tumor detected
                                               |
                                               --> VGG19 U-Net --> Tumor mask + overlay
```

The application keeps the detection and classification tasks independent. Tumor presence can be checked with the detection button, while classification and probability results are displayed automatically after an image is uploaded. Segmentation is enabled only when the classifier predicts a tumor class.

## Models

| Component | Model | Output | Application use |
|---|---|---|---|
| Tumor detection | Modified Xception | 2 classes: No tumor, Tumor | Presence/absence detection |
| Tumor classification | Fine-tuned VGG16 | 4 classes: Glioma, Meningioma, No tumor, Pituitary | Multi-class MRI classification |
| Tumor segmentation | VGG19 encoder with U-Net decoder | Binary 224 x 224 spatial mask | Tumor region segmentation |

### Tumor Detection

The detection notebook uses a modified Xception network pretrained on ImageNet. It adds global average pooling and dense layers with dropout, Gaussian noise, and batch normalization. The deployed model returns two softmax probabilities:

1. No tumor
2. Tumor

### Tumor Classification

The classification notebooks use a fine-tuned VGG16 backbone with ImageNet weights. The `Updated` notebook uses the following structure:

- Input: 224 x 224 RGB image
- Frozen VGG16 feature trunk
- Fine-tuning from `block5_conv2`
- Global average pooling
- 256-unit dense classification head with dropout and L2 regularization
- 4-unit softmax output
- Sparse categorical cross-entropy loss
- Adam optimizer
- Cached VGG16 features for faster CPU training

### Tumor Segmentation

The segmentation notebook implements a VGG19 U-Net:

- VGG19 encoder pretrained on ImageNet
- Skip connections from `block1_conv2`, `block2_conv2`, `block3_conv4`, and `block4_conv4`
- Transposed-convolution decoder blocks
- Batch normalization and ReLU activation
- 224 x 224 input
- One-channel sigmoid output
- Dice coefficient and Dice-based loss
- 0.5 threshold for binary mask visualization

## Dataset

The repository includes a brain-MRI dataset organized into training and testing splits:

```text
Dataset/
  Training/
    glioma_tumor/
    meningioma_tumor/
    no_tumor/
    pituitary_tumor/
  Testing/
    glioma_tumor/
    meningioma_tumor/
    no_tumor/
    pituitary_tumor/
```

The segmentation notebook additionally uses a Kaggle brain-MRI segmentation dataset containing images and masks.

## Recorded Results

The following values are reported in the project notebooks and should not be interpreted as clinical performance guarantees:

| Task | Reported metric | Result |
|---|---|---|
| Tumor detection | Test accuracy | 97.03% |
| Tumor classification | Test accuracy | 92.50% |
| Tumor segmentation | Mean Dice per test image | 0.7175 |

The VGG16 classification notebook reports validation accuracy up to 98.49% during training and 92.50% on the test split. The segmentation notebook reports its best validation soft-Dice value as 0.7976.

## Streamlit Application

The app is located at [`App/main.py`](App/main.py) and uses three deployed model files:

```text
App/models/
  brain_tumor_detection.h5
  brain_tumor_classification.h5
  brain_tumor_segmentation.h5
```

The app also searches `models/`, `model/`, `App/models/`, and `App/model/` for alternate model locations and matching filenames.

### Application Workflow

1. Upload a brain MRI image.
2. Select **Detect tumor / no tumor** to run the Xception detector.
3. View the automatic VGG16 four-class classification and confidence scores.
4. If a tumor type is predicted, select **Generate segmentation map**.
5. View the original MRI, predicted mask, and colored overlay.

## Installation

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The pinned environment uses TensorFlow 2.16.2 and Streamlit 1.25.0.

### Run the App

From the repository root:

```bash
python -m streamlit run App/main.py
```

Streamlit will print a local URL, typically `http://localhost:8501`.

## Notebook Files

| Notebook | Purpose |
|---|---|
| `Brain_Tumor_Detection.ipynb` | VGG16 and Xception tumor-detection experiments |
| `Brain-Tumor-Classification-Using-VGG16.ipynb` | Initial VGG16 classification workflow |
| `brain-Tumor-Classification-Using-VGG16_New.ipynb` | Cached-feature VGG16 classification workflow |
| `brain-Tumor-Classification-Using-VGG16_Updated.ipynb` | Updated VGG16 training and evaluation workflow |
| `brain-segmentation.ipynb` | Initial VGG19 U-Net segmentation workflow |
| `brain-segmentation-updated.ipynb` | Updated segmentation training and test evaluation |

## Project Structure

```text
App/
  main.py
  models/
    brain_tumor_classification.h5
    brain_tumor_detection.h5
    brain_tumor_segmentation.h5
Dataset/
  Training/
  Testing/
Images/
cache/
VGG16logs/
requirements.txt
README.md
```

## Contributors

- Touqeer Ahmed

