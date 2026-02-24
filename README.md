# Advanced Deep Learning 
## KMNIST Classification with Optimizer Comparison

---

## 1️⃣ Project Overview

This project implements a **Feedforward Neural Network (MLP)** to classify handwritten Japanese characters from the **KMNIST (Kuzushiji-MNIST)** dataset.

### 🎯 Main Objectives
- Train a neural network on KMNIST
- Compare different optimizers
- Perform hyperparameter tuning (learning rate)
- Use 5-Fold Cross-Validation
- Evaluate and visualize model performance

---

## 2️⃣ Dataset: KMNIST

**KMNIST (Kuzushiji-MNIST)** is a dataset of:

- 28×28 grayscale images
- 10 character classes
- Balanced dataset
- Similar format to MNIST

### 📥 Download Method

```python
import kagglehub

path = kagglehub.dataset_download("anokas/kuzushiji")
print("Dataset path:", path)
```

### 📦 Preprocessing Summary

- `.gz` files are extracted
- Converted into NumPy arrays
- Normalized (pixel values scaled to 0–1)
- Labels prepared for classification

---

## 3️⃣ Libraries Used

- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- kagglehub

### 🔧 Install Dependencies

```bash
pip install tensorflow pandas matplotlib scikit-learn kagglehub
```

---

## 4️⃣ Model Architecture

The model is a **Fully Connected Neural Network (MLP)**.

### 🧠 Architecture Details

| Layer | Description |
|-------|------------|
| Flatten | Converts 28×28 → 784 vector |
| Dense (128) | ReLU activation |
| Dense (64) | ReLU activation |
| Output (10) | Softmax activation |

### 🏗 Model Definition

```python
from tensorflow import keras
from tensorflow.keras import layers

def create_model():
    model = keras.Sequential([
        layers.Flatten(input_shape=(28, 28)),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    return model
```

---

## 5️⃣ Experiment Configuration

### ⚙️ Optimizers Compared
- Adam
- RMSprop
- AdamW

### 📊 Learning Rates Tested
- 0.001
- 0.01

### 🔁 Cross-Validation Setup
- 5 Folds
- 10 Epochs per fold
- Batch size = 64

### 🔢 Total Training Runs

```
3 Optimizers × 2 Learning Rates × 5 Folds = 30 Training Runs
```

---

## 6️⃣ Training Process

For each combination of:
- Optimizer
- Learning rate
- Cross-validation fold

The model is:

1. Compiled
2. Trained
3. Validated
4. Metrics stored

### 📌 K-Fold Configuration

```python
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)
```

### 📈 Metrics Collected
- Validation Accuracy
- Validation Loss
- Training Time

---

## 7️⃣ Results & Visualization

After training:

- Results are stored in a Pandas DataFrame
- Sorted by **Average Validation Accuracy**
- Displayed as a comparison table
- Visualized using Matplotlib (bar chart)

### 🔎 Sorting Example

```python
df_results = df_results.sort_values(
    by="Avg Val Accuracy",
    ascending=False
)
```

### 📊 Visualization
- Bar chart comparing optimizer + learning rate combinations
- Clear comparison of model performance

---

## 8️⃣ Objective of the Study

This study aims to determine:

- Which optimizer performs best
- Which learning rate is optimal
- Stability of performance across folds
- Trade-offs between accuracy and training time

---

## 9️⃣ How to Run the Project

1. Install dependencies
2. Open the notebook
3. Run cells sequentially
4. Wait for cross-validation training to finish
5. Review final comparison table and plots

---

## 🔟 Expected Outcome

- Best optimizer identified
- Best learning rate selected
- Reliable cross-validation results
- Clear performance visualization

---

## ✅ Conclusion

This project demonstrates:

- Practical deep learning for image classification
- Hyperparameter tuning techniques
- Optimizer comparison
- Robust evaluation using cross-validation
- Performance visualization using Pandas and Matplotlib
