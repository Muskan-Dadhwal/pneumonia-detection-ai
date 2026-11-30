
# 🫁 Pneumonia Detection AI

A deep learning-based image classification application that analyzes chest X-ray images and predicts whether the image indicates **Normal** lungs or **Pneumonia**.

## 📌 Project Overview

Pneumonia Detection AI is a machine learning project developed using deep learning and image classification techniques. It provides a simple interactive interface where users can upload a chest X-ray image and receive a model prediction along with confidence scores.

The project combines a trained deep learning model with an interactive Gradio interface to make image prediction easy to use.

## ✨ Features

- Upload chest X-ray images for analysis
- Classify images into Normal or Pneumonia
- Display prediction results
- Display confidence scores
- Interactive web-based interface
- Deep learning model built using TensorFlow/Keras

## 🧠 Technologies Used

- Python
- TensorFlow
- Keras
- Gradio
- NumPy
- Pillow
- Deep Learning
- Convolutional Neural Networks (CNN)

## 📂 Project Structure

```text
pneumonia-detection-ai/
│
├── final.py
├── xrays_pneumonia.keras
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Muskan-Dadhwal/pneumonia-detection-ai.git
```

### 2. Navigate to the project directory

```bash
cd pneumonia-detection-ai
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python final.py
```

The application will start and provide a local web link to access the interface.

## 🔬 How It Works

1. The user uploads a chest X-ray image.
2. The application preprocesses the image.
3. The trained deep learning model analyzes the image.
4. The model generates a prediction.
5. The interface displays the predicted class and confidence scores.

## 🎯 Model Classes

- **NORMAL** – X-ray classified as Normal
- **PNEUMONIA** – X-ray classified as Pneumonia

## 🚀 Future Improvements

- Improve model accuracy and generalization
- Add Grad-CAM visualization for explainable AI
- Expand evaluation using additional metrics
- Improve deployment and accessibility
- Add more robust validation on unseen data

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not a medical diagnostic tool and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

## 👩‍💻 Author

**Muskan Dadhwal**

B.Tech – Computer Science & Artificial Intelligence
