# 🌸 Petals to the Metal: 104-Class Flower Classification Benchmark

[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Computer%20Vision-blue)]()
[![Models](https://img.shields.io/badge/Models-CNN%20%7C%20Transfer%20Learning%20%7C%20Qwen--VL-green)]()
[![Dataset](https://img.shields.io/badge/Dataset-104%20Classes-orange)]()

## 📌 Overview
A reproducible end-to-end **image classification benchmark** built to classify **104 flower species** using the **Petals to the Metal** dataset. This project systematically compares a **custom CNN trained from scratch**, three classic **ImageNet-pretrained CNNs (VGG, ResNet, GoogLeNet)**, a **Vision-Language Model (Qwen-VL)** in zero-shot mode, and a **CNN Ensemble** to evaluate whether combining architectures boosts generalization.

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

---

# 2. مشروع كشف النصوص المولّدة بالذكاء الاصطناعي (NLP & Transformers)

```markdown
# 🤖 AI-Generated Text Detection: RNNs vs. Transformers (HC3 Benchmark)

[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-NLP-purple)]()
[![Models](https://img.shields.io/badge/Models-RNN%20%7C%20LSTM%20%7C%20BERT%20%7C%20RoBERTa-blue)]()
[![Dataset](https://img.shields.io/badge/Dataset-HC3%20(English)-yellow)]()

## 📌 Overview
A reproducible **binary classification system** designed to distinguish **Human-written text (0)** from **AI-generated text (1)**. This project delivers a controlled comparison between recurrent models trained from scratch (**RNN, LSTM**) and pretrained Transformer encoders (**BERT, RoBERTa**), investigating the impact of **text preprocessing, fine-tuning, and classifier head design**.

---

## 📊 Dataset & Preparation
- **Dataset:** English **HC3 (Human ChatGPT Comparison Corpus)** — [Hugging Face](https://huggingface.co/datasets/Hello-SimpleAI/HC3)
- **Data Curation:**
  - Paired **1 non-empty Human answer (label `0`)** and **1 ChatGPT answer (label `1`)** per eligible question.
  - Class balance and text-length distribution analysis.
- **Leak-Free Splitting:**
  - Grouped **by question** into **70% Train / 10% Validation / 20% Test** (stratified by source where feasible) to prevent duplicate questions/answers from leaking across splits.
  - Fixed random seeds with saved split IDs.
- **Dual Text Variants:**
  - **Raw Text:** Original unmodified text.
  - **Preprocessed Text:** Lowercased, punctuation & stop-words removed, and lemmatized (e.g., via NLTK).
- **Tokenization:**
  - Vocabulary for RNN/LSTM built **strictly from training data**.
  - Pretrained tokenizers with padding, truncation, and attention masks for BERT/RoBERTa.

---

## 🧠 Models & Architecture Scope
1. **Recurrent Models (From Scratch):**
   - Separate **RNN** and **LSTM** classifiers built with trainable embeddings, recurrent layers, and a binary classification head.
2. **Pretrained Transformers:**
   - **BERT-base** and **RoBERTa-base** using the **768-dimensional first-token representation**.
   - **Required Classification Head:**
     $$768 \rightarrow 512 \rightarrow 256 \rightarrow 128 \rightarrow 64 \rightarrow 1$$
   - Trained with **Binary Cross-Entropy** and **Adam**, outputting **Sigmoid probabilities** at inference.
   - Two-stage training: **Frozen Encoder** (head only) followed by selective **Layer Fine-Tuning**.

---

## 🔬 Experimental Setup
- **Controlled Comparisons:**
  - All 4 architectures trained on both **Raw** and **Preprocessed** text.
  - Transformers: *Frozen Encoder* vs. *Fine-Tuning*.
  - Classifier Heads: Required MLP head vs. at least **1 alternative head configuration** (for BERT & RoBERTa).
- **Hyperparameter Tuning:** At least **2 learning rates** and **1 additional hyperparameter** (e.g., dropout, hidden size, or batch size) tuned on validation data only.
- **Style-Cue Analysis:** Explicit discussion on how preprocessing removes writing-style cues, punctuation, and contextual signals.

---

## 📈 Evaluation & Error Analysis
- Best raw and preprocessed versions of all 4 models evaluated on the **untouched test set** with **AI text as the positive class**.
- **Metrics Reported:** Accuracy, Precision, Recall, Specificity, F1-Score, Inference Time, Classification Threshold, and Confusion Matrices.
- **Diagnostics:**
  - Training/validation curves and *Best Validation Accuracy vs. Learning Rate*.
  - Cross-comparisons: `RNN vs. LSTM`, `BERT vs. RoBERTa`, `Recurrent vs. Transformer`, preprocessing, fine-tuning, and heads.
  - Error analysis across topics & text lengths (False Positives, False Negatives, and generalization limits from HC3 to newer LLMs).
- **Ready-to-Use Inference:** A Python inference function that loads a saved checkpoint + matching vocabulary/tokenizer to return the predicted class and AI probability. *(Note: Predictions are probabilistic and not proof of authorship.)*

---

## 📦 Deliverables
- Python Notebooks for data preparation, training, experiments, evaluation, and inference.
- Saved checkpoints (or links), vocabulary/tokenizer files, experiment logs, and generated plots.
- Comprehensive **PDF Technical Report** and reproducible dependency/execution instructions.
```[cite: 16, 17]

لو حابب أدمج الاتنين في `README` واحد كـ Portfolio للمشروعين أو أزود قسم `Project Structure` و `Installation` جاهز، قولي!
