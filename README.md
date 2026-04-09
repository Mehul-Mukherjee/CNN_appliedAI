# CNN Image Classifier (MNIST)

This project implements a Convolutional Neural Network (CNN) using PyTorch to classify handwritten digits (0–9) from the MNIST dataset.

---

## 🚀 Project Overview

A deep learning model was built and trained on the MNIST dataset to recognize handwritten digits. The CNN extracts hierarchical features from images using convolutional layers and achieves strong performance with very low training loss.

---

## 🧠 Model Architecture

* Convolutional Layer 1: 1 → 32 filters (3×3)
* Convolutional Layer 2: 32 → 64 filters (3×3)
* MaxPooling layers for dimensionality reduction
* Fully Connected Layer: 128 neurons
* Output Layer: 10 classes (digits 0–9)

---

## ⚙️ Tech Stack

* Python
* PyTorch
* Torchvision
* Matplotlib
* NumPy

---

## 📊 Training Details

* Dataset: MNIST (60,000 training images)
* Optimizer: Adam
* Loss Function: CrossEntropyLoss
* Epochs: 5
* Batch Size: 64

---

## 📉 Results

### 🔢 Training Loss per Epoch

* Epoch 1: 0.1848
* Epoch 2: 0.0505
* Epoch 3: 0.0333
* Epoch 4: 0.0258
* Epoch 5: 0.0199

👉 The model shows **smooth and stable convergence**, indicating effective learning.

---

### 🎯 Test Accuracy

* **99.05% accuracy on MNIST test dataset**

👉 This demonstrates **high generalization performance** on unseen data.

---

### 📈 Loss Curve

<p align="center">
  <img src="results/loss.png" width="500"/>
</p>

---

### 📈 Loss Curve

<p align="center">
  <img src="results/loss.png" width="500"/>
</p>

---

## 📁 Project Structure

```
CNN_appliedAI/
│── model.py
│── train.py
│── requirements.txt
│── results/
│     └── loss.png
```

---

## 🧠 Key Learnings

* Implemented Convolutional Neural Networks using PyTorch
* Understood feature extraction via convolution layers
* Applied backpropagation in deep learning models
* Worked with a real-world dataset (MNIST)
* Visualized training performance using loss curves

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python train.py
```

---

## 📌 Future Improvements

* Add test accuracy evaluation (~98% expected)
* Visualize predictions on test images
* Add confusion matrix
* Experiment with deeper architectures

---

## 👤 Author

Mehul Mukherjee
