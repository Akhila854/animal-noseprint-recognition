# 🐾 Animal Noseprint Recognition

A deep learning system for **animal identity recognition via noseprint images**,
built as part of an M.Sc. IT Engineering thesis at SRH University Heidelberg.

Uses transfer learning (MobileNetV2) for classification and ResNet50 + OpenCV
for feature extraction and keypoint visualisation.

---

## 📊 Model Architecture

```
Input Image (224×224×3)
        │
        ▼
MobileNetV2 (ImageNet weights, frozen)
        │
GlobalAveragePooling2D
        │
Dense(1024, ReLU)
        │
Dense(num_classes, Softmax)
        │
        ▼
  Animal Identity
```

**Feature Extraction Pipeline (ResNet50 + OpenCV):**
```
Raw Noseprint Image
      │
Histogram Equalisation (contrast enhancement)
      │
Gaussian Blur (noise reduction)
      │
Canny Edge Detection
      │
ORB Keypoint Detection & Description
      │
ResNet50 Feature Map (1, 7, 7, 2048)
```

---

## 🔥 Features

- **Transfer Learning** — MobileNetV2 backbone (ImageNet pretrained, frozen base)
  with custom classification head trained on noseprint dataset
- **Dual model pipeline** — ResNet50 for deep feature extraction, MobileNetV2
  for classification
- **Computer Vision preprocessing** — Histogram equalisation, Gaussian blur,
  Canny edge detection, ORB keypoint matching
- **Configurable** — easy to extend with new animal classes by adding folders
  to the dataset directory
- **Visualisation** — side-by-side display of original image, edges, and keypoints

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | TensorFlow / Keras |
| Backbone models | MobileNetV2, ResNet50 (ImageNet) |
| Computer Vision | OpenCV (cv2) |
| Data augmentation | ImageDataGenerator |
| Optimiser | Adam (lr=1e-4) |
| Language | Python 3.10+ |

---

## 🚀 Quick Start

```bash
git clone https://github.com/Akhila854/animal-noseprint-recognition.git
cd animal-noseprint-recognition
pip install -r requirements.txt
```

**Prepare your dataset:**
```
data/
└── animals/
    ├── DOG/
    │   ├── nose1.jpg
    │   └── nose2.jpg
    ├── CAT/
    │   └── nose1.jpg
    └── COW/
        └── nose1.jpg
```

**Train:**
```bash
python noseprint_classifier.py
```

**Visualise a noseprint:**
```python
from noseprint_classifier import visualize_noseprint
visualize_noseprint("data/animals/DOG/noseprint.jpeg")
```

**Predict:**
```python
from noseprint_classifier import predict_animal_nose
predict_animal_nose("data/animals/DOG/test.jpeg", class_indices=class_indices)
```

---

## 📁 Project Structure

```
animal-noseprint-recognition/
├── noseprint_classifier.py   # Main model: training, inference, visualisation
├── requirements.txt
├── data/
│   └── animals/              # Dataset (not tracked in git)
│       └── <class>/
│           └── *.jpg
└── README.md
```

---

## 📦 Requirements

```
tensorflow>=2.12.0
opencv-python>=4.8.0
numpy>=1.24.0
matplotlib>=3.7.0
```

---

## 🎓 Context

This project was developed as part of an M.Sc. thesis on **Automatic Animal
Noseprint Recognition** at SRH University Heidelberg (2024–2025). Noseprints
are unique biometric identifiers for animals — analogous to human fingerprints —
and can be used for livestock tracking, wildlife monitoring, and veterinary
identification.
