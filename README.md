# Hand Gesture Recognition Using Deep Learning

##  Project Overview

This project focuses on developing a **Hand Gesture Recognition (HGR)** system using Computer Vision and Deep Learning. The system recognizes 18 different static hand gestures from RGB images and supports real-time gesture classification through a webcam.

The project explores and compares two different approaches:
- **Classical Machine Learning:** Handcrafted feature extraction combined with Support Vector Machine (SVM).
- **Deep Learning:** Transfer Learning using EfficientNetB0.

The system uses the HaGRID (Hand Gesture Recognition Image Dataset) to train and evaluate the models.

##  Objectives

- Develop an accurate hand gesture classification system.
- Compare traditional machine learning techniques with deep learning approaches.
- Apply transfer learning using EfficientNetB0.
- Implement real-time hand detection and gesture recognition.
- Evaluate model performance using classification metrics and confusion matrices.

## Dataset

**HaGRID – Hand Gesture Recognition Image Dataset**

The dataset contains more than 550,000 images representing 18 static hand gestures.

For this project, a balanced subset of 30,000 images was used, with a maximum of 2,000 images per class.

The dataset provides bounding box annotations that allow precise hand localization and cropping.

## Methodology

### 1. Classical Machine Learning Approach

A traditional computer vision pipeline was implemented using handcrafted features:

- Histogram of Oriented Gradients (HOG)
- Local Binary Patterns (LBP)
- Convex Hull Geometry
- Convexity Defects
- Hu Moments

The extracted features were normalized using StandardScaler, reduced using PCA, and classified using Linear Support Vector Machine (LinearSVC).

**Macro F1-Score: 0.77**

### 2. Deep Learning Approach

An advanced model was developed using EfficientNetB0 with Transfer Learning.

Key components:
- Pretrained ImageNet weights.
- Custom classification head with Global Average Pooling and Dense layers.
- ReLU and Softmax activation functions.
- Dropout regularization.
- Fine-tuning of the last 30 layers.
- Data augmentation using horizontal flipping and random rotation.

**Training Configuration:**
- Image Size: 224 × 224
- Batch Size: 32
- Epochs: 10
- Optimizer: Adam
- Learning Rate: 0.0001
- Loss Function: Categorical Crossentropy

## Real-Time Gesture Recognition

The trained EfficientNetB0 model was integrated with:

- **MediaPipe:** Real-time hand detection and tracking.
- **OpenCV:** Webcam capture and image processing.
- **Temporal Smoothing:** Stabilizing predictions across consecutive frames.

The system displays predicted gestures and confidence scores during live webcam operation.

## Results

The EfficientNetB0 model achieved the following results:

| Metric | Result |
|---|---:|
| Training Accuracy | 92.46% |
| Validation Accuracy | 91.62% |
| Test Accuracy | 91.58% |
| Macro F1-Score | 0.92 |
| Validation Loss | 0.2796 |

### Model Comparison

| Metric | Classical ML | EfficientNetB0 |
|---|---:|---:|
| Macro F1-Score | 0.77 | 0.92 |
| Feature Extraction | Handcrafted | Deep Learning |
| Classification | LinearSVC | Softmax |

The EfficientNetB0 approach significantly outperformed the classical baseline in classification performance.

## Technologies & Tools

- Python
- TensorFlow
- Keras
- EfficientNetB0
- OpenCV
- MediaPipe
- Scikit-learn
- NumPy
- Matplotlib
- Seaborn

## Challenges & Limitations

Some challenges encountered during development included:

- Managing large-scale image data and preprocessing.
- Handling variations in lighting and hand orientation.
- Distinguishing visually similar gestures.
- Reducing prediction fluctuations during real-time inference.
- Managing computational and memory limitations.

## Future Improvements

- Train on the complete HaGRID dataset.
- Explore lightweight architectures such as MobileNetV3.
- Combine CNN features with MediaPipe hand landmarks.
- Improve robustness under different lighting conditions.
- Extend the system to dynamic hand gesture recognition.

## Contributors

- **Qais Al-Nashash**
- **Ola Al-Dalahmeh**

## References

Kapitanov, A., et al. (2024). *HaGRID – HAnd Gesture Recognition Image Dataset*. Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV).

Dataset: https://github.com/hukenovs/hagrid

---

**Developed as part of the Computer Vision course – Al-Ahliyya Amman University (2025/2026).**



