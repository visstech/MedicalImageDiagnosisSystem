# 🫁 Medical Image Diagnosis System using Deep Learning

An AI-powered Medical Image Diagnosis System that analyzes Chest X-Ray images and predicts whether a patient has **Pneumonia** or is **Normal** using **EfficientNet Transfer Learning**, **PyTorch**, and **Streamlit**.

The system also provides **Grad-CAM visual explanations** and generates a downloadable **PDF medical report**.

---

## 🚀 Features

✅ Chest X-Ray Image Classification

✅ EfficientNet-B0 Transfer Learning

✅ Pneumonia vs Normal Detection

✅ Grad-CAM Explainable AI Visualization

✅ PDF Medical Report Generation

✅ Streamlit Interactive Web Application

✅ GPU/CPU Support

✅ Model Confidence Score

✅ Production-Ready Project Structure

---

## 📸 Application Screenshots

### Home Page

> Add screenshot here

```text
screenshots/home_page.png
```

### Prediction Result

> Add screenshot here

```text
screenshots/prediction_result.png
```

### Grad-CAM Visualization

> Add screenshot here

```text
screenshots/gradcam_result.png
```

---

## 🏗️ Project Architecture

```text
Chest X-Ray Image
        │
        ▼
Image Preprocessing
        │
        ▼
EfficientNet-B0
(Transfer Learning)
        │
        ▼
Feature Extraction
        │
        ▼
Classification Layer
        │
        ▼
Prediction
(NORMAL / PNEUMONIA)
        │
        ├────────────► Confidence Score
        │
        ├────────────► Grad-CAM Heatmap
        │
        └────────────► PDF Medical Report
```

---

## 📂 Project Structure

```text
MedicalImageDiagnosisSystem/
│
├── app/
│   └── app.py
│
├── model/
│   └── model.py
│
├── src/
│   ├── train.py
│   └── dataset.py
│
├── models/
│   └── best_model.pth
│
├── screenshots/
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

---

## 🧠 Deep Learning Model

### Base Model

- EfficientNet-B0

### Framework

- PyTorch

### Transfer Learning

- ImageNet Pretrained Weights

### Classification Classes

| Class ID | Label |
|-----------|---------|
| 0 | NORMAL |
| 1 | PNEUMONIA |

---

## 📊 Dataset

Chest X-Ray dataset containing:

- NORMAL images
- PNEUMONIA images

Dataset Structure:

```text
train/
├── NORMAL
└── PNEUMONIA

val/
├── NORMAL
└── PNEUMONIA

test/
├── NORMAL
└── PNEUMONIA
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/visstech/MedicalImageDiagnosisSystem.git
```

### Navigate to Project

```bash
cd MedicalImageDiagnosisSystem
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Train Model

```bash
python src/train.py
```

Trained model will be saved as:

```text
models/best_model.pth
```

---

## 🌐 Run Streamlit Application

```bash
streamlit run app/app.py
```

Application URL:

```text
http://localhost:8501
```

---

## 🔥 Grad-CAM Explainability

Grad-CAM helps visualize which regions of the Chest X-Ray influenced the model's prediction.

Benefits:

- Improves model interpretability
- Enhances trust in AI predictions
- Highlights potential infection regions

---

## 📄 PDF Medical Report

Generated report contains:

- Prediction Result
- Confidence Score
- Timestamp
- AI Disclaimer

---

## 🛠️ Technologies Used

### Deep Learning

- PyTorch
- TorchVision

### Computer Vision

- OpenCV
- Pillow

### Web Application

- Streamlit

### Explainable AI

- Grad-CAM

### Report Generation

- ReportLab

### Data Processing

- NumPy

---

## 🎯 Future Enhancements

- Multi-Disease Detection
- Tuberculosis Detection
- COVID-19 Detection
- Lung Cancer Detection
- Patient History Database
- Doctor Dashboard
- Cloud Deployment
- REST API Integration

---

## ⚠️ Disclaimer

This project is intended for educational and research purposes only.

It should not be used as a substitute for professional medical diagnosis, treatment, or healthcare advice.

---

## 👨‍💻 Author

**Vi.S.Senthil Kumar**

Software Engineer | AI & Machine Learning Enthusiast

GitHub:

https://github.com/visstech

---

## ⭐ Support

If you found this project useful:

⭐ Star the repository

🍴 Fork the repository

📢 Share with others