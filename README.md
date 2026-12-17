# 🌸 Petals to the Metal: 104-Class Flower Classification Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Computer%20Vision-blue)]()
[![Models](https://img.shields.io/badge/Models-CNN%20%7C%20Transfer%20Learning%20%7C%20Qwen--VL-green)]()
[![Dataset](https://img.shields.io/badge/Dataset-104%20Classes-orange)]()

## 📌 Overview
A reproducible end-to-end **image classification benchmark** built to classify **104 flower species** using the **Petals to the Metal** dataset. This project systematically compares a **custom CNN trained from scratch**, three classic **ImageNet-pretrained CNNs (VGG, ResNet, GoogLeNet)**, a **Vision-Language Model (Qwen-VL)** in zero-shot mode, and a **CNN Ensemble** to evaluate whether combining architectures improves generalization.

---

## 📊 Dataset & Preparation
- **Dataset:** *Petals to the Metal* (104 flower classes) — [Google Drive Link](https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing)
- **Splitting Strategy:**
  - Training data split into **80% Train / 20% Validation** (stratified where feasible).
  - Separate **untouched Test Set** reserved strictly for final evaluation.
- **Reproducibility & Pipeline:**
  - Fixed random seeds, saved split indices, and a unified `class-to-index` mapping across all models.
  - Architecture-specific normalization, resizing, and scaling.
  - **Random Data Augmentation** applied strictly to the training set.
  - Full exploratory visualization: image samples, dimensions, class labels, and class distribution plots.

---

## 🧠 Models & Architecture Scope
1. **Custom CNN (From Scratch):** Randomly initialized weights featuring Convolution, Activation, Pooling, and a 104-class output layer with multiclass loss.
2. **Pretrained CNNs (Transfer Learning & Fine-Tuning):**
   - **VGG**, **ResNet**, and **GoogLeNet** initialized with **ImageNet weights** and adapted 104-class heads.
   - Two-stage training per architecture: **Frozen Backbone** (head training) followed by selective **Layer Fine-Tuning**.
3. **Qwen-VL (Vision-Language Model):** Pretrained VLM evaluated in **zero-shot classification** using validation-selected prompting (`Basic` vs. `Class-Constrained`) to output exactly one of the 104 allowed labels.
4. **CNN Ensemble:** Combines predictions across CNN models to investigate performance gains.

---

## 🔬 Experimental Setup
- **Controlled Comparisons:**
  - Custom CNN: *Without Augmentation* vs. *With Augmentation*.
  - VGG, ResNet & GoogLeNet: *Frozen Backbone* vs. *Fine-Tuning*.
  - Qwen-VL: *Basic Zero-Shot Prompt* vs. *Class-Constrained Prompt* (selected on validation data).
- **Hyperparameter Tuning:** At least **2 learning rates** and **1 additional hyperparameter** per CNN architecture.
- **Checkpointing:** Epoch-wise checkpoints saved; best model selected exclusively on validation performance. All runs log losses, accuracies, configurations, and training times.

---

## 📈 Evaluation & Error Analysis
- Final evaluation of all **5 models + CNN Ensemble** on the untouched test set using:
  - **Accuracy**, **Macro F1-Score**, and **Inference Time**.
  - **Qwen-VL Invalid Output Rate** (invalid predictions counted as incorrect and reported separately).
- **Visualizations & Diagnostics:**
  - Confusion matrices highlighting the most frequently confused classes.
  - Training/validation learning curves comparing augmentation, transfer learning, fine-tuning, and hyperparameters.
  - Visual grid of correct vs. misclassified predictions with failure-pattern analysis and VLM resource discussion.

---

## 📦 Deliverables
- Python Notebooks for data preparation, training, experiments, evaluation, and inference.
- Saved model checkpoints (or links), Qwen-VL identifier/adapter weights, experiment logs, and figures.
- Comprehensive **PDF Technical Report**.
```[cite: 13, 14, 15]
