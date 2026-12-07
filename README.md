# 🏛️ Large-Scale Landmark Recognition using VGG19 Transfer Learning

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-5C3EE8?logo=opencv&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2-F7931E?logo=scikit-learn&logoColor=white)

A deep learning computer vision pipeline designed to classify global landmarks across **33,498 distinct classes** using a fine-tuned **VGG19** Convolutional Neural Network architecture and custom memory-efficient batch generators.

---

## 📌 Key Engineering Highlights
* **High-Cardinality Classification:** Processed and filtered a raw dataset of **4.13M+ image records** down to **48,632 curated samples** spanning **33,498 unique landmark classes**.
* **Custom Batch Data Pipeline:** Engineered a custom batch loader (`get_batch`) using OpenCV (`cv2`) and NumPy to dynamically read, resize (`224x224x3`), normalize, and encode images on the fly—preventing RAM overflow on large image datasets.
* **Transfer Learning Architecture:** Adapted a pre-trained **VGG19** backbone (`139.5M` parameters) by injecting an input `BatchNormalization` layer and replacing the classification head with a `33,498`-unit `Softmax` output layer.
* **Long-Tail Data Analysis:** Conducted exploratory data analysis (EDA) on severe class imbalance (mean `1.45` images/class, max `139` images/class) to guide sampling and training strategy.

---

## 🏗️ Model Architecture & Pipeline

```text
Raw Dataset (4.13M rows) ──▶ Prefix Filtering (48,632 images | 33,498 classes)
                                      │
                                      ▼
                     Custom OpenCV Batch Generator (224x224x3, Normalized)
                                      │
                                      ▼
               BatchNormalization ──▶ VGG19 Feature Extractor ──▶ Dense(33498, Softmax)