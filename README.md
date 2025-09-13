# 🌱 Plant Disease Detection using Deep Learning and Reinforcement Learning

This project presents a hybrid approach to plant disease detection and classification using Deep Learning (CNNs) and Reinforcement Learning (DQN with MDP-based feature selection). The goal is to support sustainable agriculture by enabling early detection of plant diseases, optimizing fertilizer use, and improving yield outcomes.

---

## 📌 Project Overview

Plant diseases cause major crop losses globally. Early and accurate detection is critical for:

- Preventing disease spread
- Optimizing pesticide and fertilizer use
- Reducing costs and environmental damage
- Supporting sustainable farming practices

**This project leverages:**
- **CNNs (Deep Learning):** To classify diseases across Tomato, Potato, and Pepper Bell plants.
- **Reinforcement Learning (DQN + MDP):** For feature selection and disease classification on extracted image features.
- **K-Means Clustering:** For estimating affected leaf areas to recommend optimal fertilizer usage.

---

## 🎯 Objectives

**Deep Learning (CNN):**
- Train a CNN with a custom activation function for multi-class classification (15 plant diseases).
- Achieved **94.38% accuracy**.

**Reinforcement Learning (DQN):**
- Applied DQN on extracted features (RGB bins, edges, textures).
- Classified Tomato diseases (Bacterial Spot vs Yellow Leaf Curl Virus).
- Achieved **61% accuracy**.

**Markov Decision Process (Feature Selection):**
- Used FSRLearning library for feature selection.
- Selected top 15 features and trained Gaussian Naive Bayes (GNB) for classification.

**Fertilizer Recommendation:**
- Estimated affected leaf areas using K-Means clustering.
- Generated crop-specific fertilizer recommendations.

---

## 📊 Dataset

- **PlantVillage Dataset** (20,639 images)
  - **Pepper Bell:** Healthy, Bacterial Spot
  - **Potato:** Healthy, Early Blight, Late Blight
  - **Tomato:** Healthy + 9 disease categories
- [Dataset link: PlantVillage on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

---

## ⚙️ Experimental Setup

- **Environment:** Kaggle Notebook with GPU (T4)
- **Libraries Used:**
  - TensorFlow / Keras
  - OpenCV, PIL, Matplotlib, NumPy, Pandas
  - FSRLearning (for RL feature selection)
  - Scikit-learn (Naive Bayes, preprocessing)

---

## 🏗️ Methodology

### 1. CNN Model (Deep Learning)
- **Input:** Images resized to 64×64×3
- **Layers:** Conv → MaxPool → Conv → MaxPool → Dropout → Dense → Dropout → Softmax
- **Custom Activation Function:** Combines exponential and logarithmic transformations for stability and better non-linearity.

### 2. DQN Model (Reinforcement Learning)
- **Input:** Feature vectors extracted from plant images
- **Architecture:** Dense(64) → Dense(64) → Output(2 actions)
- **Training:** Epsilon-greedy strategy, replay buffer, target model updates

### 3. Feature Selection via MDP
- **Extracted features:** Color histograms, edges, GLCM textures
- **RL-based feature ranking → Selected top 15 features**
- **Trained GNB classifier for final predictions**

### 4. Clustering & Fertilizer Recommendation
- **Applied K-Means clustering** to quantify disease spread on leaves
- **Calculated fertilizer needs** based on affected leaf area

---

## 📈 Results

| Metric     | CNN (DL) | DQN (RL) |
|------------|----------|----------|
| Precision  | 0.943    | 0.69     |
| Recall     | 0.943    | 0.60     |
| F1-Score   | 0.943    | 0.45     |
| Accuracy   | 94.38%   | 61%      |

- **CNN outperformed RL for classification.**
- **RL + MDP showed promise in feature selection and lightweight classification tasks.**

---

## 🚀 Future Work

- Improve RL accuracy with better reward shaping and hybrid models.
- Deploy on Raspberry Pi with OpenCV for real-time detection in farms.
- Expand dataset to include more crops and disease types.

---

## 👥 Contributors

- Prince Patel