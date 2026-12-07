# Deep Learning Practical Exam — Set A

## Project Overview

This repository contains the complete implementation, trained model artifacts, preprocessed image outputs, and written analysis for **Set A** of the Deep Learning Practical Exam. The project consists of **five standalone mini-projects** covering tabular neural networks, classical computer vision preprocessing, convolutional image classification, recurrent sequence forecasting, and transformer-based natural language inference.

---

## Repository Structure

```text
deep-learning-practical-exam-set-a/
├── PracticalExam.ipynb   # Main executed Colab/Jupyter notebook with all 5 steps & reflections
├── ann_diabetes_model.h5                    # Saved Keras ANN model (Step 1)
├── cnn_cifar10_model.h5                     # Saved Keras CNN model (Step 3)
├── rnn_airline_model.h5                     # Saved Keras SimpleRNN model (Step 4)
├── outputs/                                 # Saved OpenCV 5x5 preprocessing grid & individual stage images (Step 2)
├── summary_report.md                        # Concise narrative report summarizing tasks, learnings & next steps
├── requirements.txt                         # Python package dependencies
└── README.md                                # Project documentation & detailed task summaries
```

---

## Detailed Summary of All Tasks

### Step 1: Artificial Neural Network (ANN) — Tabular Binary Classification
* **Goal:** Predict whether a patient has diabetes (`Outcome`: `0` = No Diabetes, `1` = Diabetes) based on clinical diagnostic measurements.
* **Dataset:** Pima Indians Diabetes Dataset (`pima-indians-diabetes.csv` — 768 patient rows, 8 numerical medical features: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`).
* **Preprocessing:**
  * Assigned explicit column headers and verified zero `NaN` values.
  * Replaced physiologically impossible `0` entries in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` with each column's median computed over positive values.
  * Standardized all 8 features using `StandardScaler` and performed a stratified 80% train / 20% test split (`random_state=42`).
* **Model Architecture & Training:**
  * `Sequential([Dense(16, activation='relu'), Dense(8, activation='relu'), Dense(1, activation='sigmoid')])`
  * Compiled with `adam` optimizer and `binary_crossentropy` loss; trained for `50` epochs (`batch_size=32`, `validation_split=0.2`).
* **Outputs & Saved Artifact:** Side-by-side training vs. validation accuracy and loss curves, test Accuracy (~72.7%), Precision, Recall, F1-Score, Confusion Matrix, and saved weights in `ann_diabetes_model.h5`.

---

### Step 2: OpenCV — Image Preprocessing Pipeline
* **Goal:** Build a deterministic computer vision preprocessing pipeline to clean images, detect structural edges, and localize the primary object region prior to model ingestion.
* **Dataset:** 5 RGB images processed uniformly through a 5-stage pipeline.
* **Pipeline Stages:**
  1. **Original (BGR $\rightarrow$ RGB):** Loaded via `cv2.imread`, inspected image tensor shapes, and converted from OpenCV's default BGR channel order to RGB for accurate visualization.
  2. **Resize ($128 \times 128$):** Standardized spatial dimensions using `cv2.resize` for uniform input sizing.
  3. **Grayscale Conversion:** Reduced 3 color channels to 1 luminance channel via `cv2.cvtColor(..., cv2.COLOR_RGB2GRAY)`.
  4. **Gaussian Blur ($5 \times 5$) & Canny Edge Detection:** Applied `cv2.GaussianBlur(..., (5, 5), 0)` to suppress high-frequency pixel noise, followed by `cv2.Canny(..., 100, 200)` to extract sharp intensity boundaries.
  5. **Contour Detection & Bounding Box:** Extracted external contours with `cv2.findContours`, selected the largest contour by area, and drew a green bounding rectangle (`(0, 255, 0)`) using `cv2.boundingRect`.
* **Outputs & Saved Artifacts:** Combined $5 \times 5$ comparison grid (`outputs/opencv_5x5_grid.png`) and individual stage images saved inside `outputs/`.

---

### Step 3: Convolutional Neural Network (CNN) — Multi-Class Image Classification
* **Goal:** Classify $32 \times 32$ color images across 10 object categories (`airplane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`).
* **Dataset:** Built-in Keras **CIFAR-10** dataset, sliced to **20,000 training** images and **4,000 test** images, normalized to `[0, 1]`, with one-hot encoded target labels.
* **Model Architecture & Training:**
  * `Conv2D(32, (3, 3), activation='relu')` $\rightarrow$ `MaxPooling2D((2, 2))`
  * `Conv2D(64, (3, 3), activation='relu')` $\rightarrow$ `MaxPooling2D((2, 2))`
  * `Flatten()` $\rightarrow$ `Dense(64, activation='relu')` $\rightarrow$ `Dense(10, activation='softmax')`
  * Compiled with `adam` and `categorical_crossentropy`; trained for `10` epochs (`batch_size=64`, `validation_split=0.1`).
* **Outputs & Saved Artifact:** Separate Accuracy and Loss training plots, Test Accuracy, full per-class `classification_report`, a 10-image grid comparing True vs. Predicted labels (highlighting misclassifications in red), and saved model `cnn_cifar10_model.h5`.

---

### Step 4: Recurrent Neural Network (RNN) — Time-Series Sequence Prediction
* **Goal:** Forecast next-month international airline passenger counts from the preceding 12 months of historical observations.
* **Dataset:** Monthly Airline Passengers (`airline-passengers.csv`, 144 monthly data points from January 1949 to December 1960).
* **Preprocessing:**
  * Scaled passenger counts to `[0, 1]` via `MinMaxScaler`.
  * Constructed sliding windows of `look_back = 12` months reshaped into `(samples, 12, 1)`.
  * Split chronologically into 80% training and 20% testing **without shuffling** to preserve temporal causality and prevent data leakage.
* **Model Architecture & Training:**
  * `Sequential([SimpleRNN(50, activation='tanh', input_shape=(12, 1)), Dense(1)])`
  * Compiled with `adam` and Mean Squared Error (`mse`) loss; trained for `50` epochs (`batch_size=16`).
* **Outputs & Saved Artifact:** Training MSE loss curve, inverse-transformed Actual vs. Train Prediction vs. Test Prediction time-series plot, Test **RMSE** (in original passenger units), and saved model `rnn_airline_model.h5`.

---

### Step 5: Transformers — Zero-Training Sentiment Inference
* **Goal:** Classify sentiment on custom movie reviews using a pre-trained and fine-tuned Transformer without training from scratch.
* **Model:** Hugging Face `pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")`.
* **Evaluation Set (25 Sentences):**
  * **10 Clearly Positive** movie reviews (`POS`)
  * **10 Clearly Negative** movie reviews (`NEG`)
  * **5 Neutral / Ambiguous & Indian-English** reviews (`NEU`), including mixed clauses and regional expressions such as `"The movie was timepass only."` and `"Total bakwaas picture."`
* **Outputs & Analysis:** Full predictions table with confidence scores, manual accuracy check across the 20 clear sentences, error/behavior inspection on the 5 ambiguous and Indian-English sentences, and a horizontal bar chart color-coded by predicted sentiment (`POSITIVE` in green, `NEGATIVE` in red).

---

### Step 6: Cross-Model Comparison & Summary Results

| Step / Topic | Task Type | Dataset Used | Key Metric | Result Achieved |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1: ANN** | Binary Classification | Pima Indians Diabetes (768 rows, 8 features) | Accuracy | `~72.73%` (see notebook output) |
| **Step 2: OpenCV** | Image Preprocessing | 5 RGB images ($128 \times 128$, $5 \times 5$ grid) | Visual / Structural | `5x5` grid & stage files saved in `outputs/` |
| **Step 3: CNN** | Multi-Class Classification | CIFAR-10 subset (20,000 train / 4,000 test) | Accuracy | See executed notebook output |
| **Step 4: RNN** | Sequence Regression | Monthly Airline Passengers (144 rows, 12-mo window) | RMSE | See executed notebook output |
| **Step 5: Transformer** | Sentiment Inference | 25 custom movie reviews (`DistilBERT SST-2`) | Accuracy (Manual) | See executed notebook output |

---
### Devanshi Kanthariya
