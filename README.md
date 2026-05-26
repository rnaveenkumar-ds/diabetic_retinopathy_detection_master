# 🧠 Diabetic Retinopathy Detection using Deep Learning (EfficientNetB0 + Grad-CAM)

## 📌 Project Overview

This project focuses on **automated detection of Diabetic Retinopathy (DR)** from retinal fundus images using **Deep Learning (CNNs)**. The system classifies retinal images into 5 severity levels and also provides **model explainability using Grad-CAM heatmaps**.

Diabetic Retinopathy is a major cause of blindness, and early detection can significantly reduce vision loss risk. This project demonstrates how AI can assist medical diagnosis through image classification.

---

## 🎯 Problem Statement

Manual diagnosis of Diabetic Retinopathy:
- Is time-consuming
- Requires expert ophthalmologists
- Can vary based on human interpretation

### Goal:
Build an AI system that:
- Classifies retinal images into severity stages
- Handles class imbalance
- Improves image quality using preprocessing
- Provides explainability (why the model predicted a class)

---

## 📊 Classes Predicted

The model predicts 5 DR stages:

| Class | Label |
|------|------|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

---

## 🧠 Model Architecture

- Backbone: **EfficientNetB0 (ImageNet pretrained)**
- Head:
  - GlobalAveragePooling2D
  - Dense (128 neurons)
  - Dropout (0.3)
  - Dense (Softmax output layer)

### Why EfficientNet?
- Lightweight and high accuracy
- Optimized for medical imaging tasks
- Better feature extraction than traditional CNNs

---

## ⚙️ Tech Stack

### Programming Language
- Python

### Libraries Used
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- KaggleHub

---

## 📂 Dataset

Dataset used:
- APTOS 2019 Diabetic Retinopathy Dataset

### Structure:
- train_images/
- val_images/
- test_images/
- CSV labels:
  - id_code
  - diagnosis

---

## 🔧 Data Preprocessing

### Steps:
- Image resizing (224x224)
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Conversion to RGB format
- Normalization handling for EfficientNet
- Label formatting and alignment

### Why CLAHE?
Improves contrast in retinal images, making lesions more visible.

---

## ⚖️ Handling Class Imbalance

Medical datasets are highly imbalanced.

### Solution used:
- Computed class weights using:

```python
compute_class_weight('balanced')
```

This ensures minority classes (Severe, Proliferative DR) are learned properly.

---

## 🔄 Data Augmentation

Applied only on training data:

- Rotation (20°)
- Zoom (0.15)
- Width shift
- Height shift
- Shear transformation
- Horizontal flip

This improves model generalization.

---

## 🧪 Training Process

### Training Settings:
- Image Size: 224×224
- Batch Size: 16
- Epochs: 3 (prototype stage)
- Optimizer: Adam (lr = 0.001)
- Loss: Categorical Crossentropy

### Callbacks:
- EarlyStopping (prevents overfitting)
- ReduceLROnPlateau (adaptive learning rate)

---

## 📈 Model Evaluation

### Metrics Used:
- Accuracy
- Loss
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

### Evaluation Tools:
- sklearn.metrics
- seaborn heatmap visualization

---

## 📊 Results Visualization

The training process includes:

- Accuracy vs Epoch graph
- Loss vs Epoch graph
- Confusion matrix heatmap

These help understand:
- Model convergence
- Overfitting behavior
- Class-wise performance

---

## 🔍 Explainability (Grad-CAM)

Grad-CAM is used to visualize **where the model is looking** while making predictions.

### Output:
- Heatmap overlay on retinal image
- Highlights disease-affected regions

### Why it matters:
In medical AI, explainability is critical for trust and validation.

---

## 🧪 Inference Pipeline

The model supports external image prediction:

### Input:
- Retinal image path

### Output:
- Predicted DR class
- Confidence score (%)

---

## 💾 Model Saving

Model saved in `.keras` format:

```bash
diabetic_retinopathy_model.keras
```

This allows:
- Reloading model anytime
- Deployment in web apps
- Integration with APIs

---

## ⚠️ Challenges Faced

- Class imbalance in medical dataset
- Large variation in image quality
- Complex preprocessing requirements
- Grad-CAM layer extraction issues
- GPU memory management
- Training stability with small epochs

---

## 🚀 Future Improvements

This project can be enhanced by:

### Model Improvements:
- Fine-tuning EfficientNet backbone
- Using Focal Loss for imbalance
- Trying EfficientNetB3/B4

### Data Improvements:
- More augmentation
- Higher resolution images
- Better dataset balancing (SMOTE-style for images)

### System Improvements:
- Streamlit web app deployment
- Flask API for predictions
- Real-time DR screening tool

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run training script
```bash
python train.py
```

### 3. Run inference
```bash
python predict.py --image path/to/image.png
```

## 🧠 Key Learnings

- Deep learning for medical imaging
- Importance of preprocessing in healthcare AI
- Handling imbalanced datasets
- Model interpretability using Grad-CAM
- End-to-end ML pipeline design

---
