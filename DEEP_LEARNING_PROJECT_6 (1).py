# 🧠 DEEP LEARNING PRACTICAL 6 — OPENING THE TRANSFORMER
# Student: Het Patel | M.Sc. IT | Roll No.: 2628010
# Python source export from the submitted Jupyter notebook.
# Note: Markdown explanations and saved cell outputs are not represented here.


# ========================================================================
# NOTEBOOK CODE CELL 1
# ========================================================================


# =============================================================================
# DEEP LEARNING PRACTICAL EXAM — SET C
# MASTER IMPORTS, LIBRARY INITIALIZATION & ENVIRONMENT CONFIGURATION
# =============================================================================
# Student Name : Patel Uren Bhupendrabhai
# Roll Number  : 11396
# Program      : MCA
# Framework    : TensorFlow / Keras, PyTorch, OpenCV, Hugging Face Transformers
# Purpose      : ANN, Machine Learning, Computer Vision, CNN, GRU, NLP
# =============================================================================


# =============================================================================
# 1. CORE PYTHON LIBRARIES
# =============================================================================

import os
import sys
import time
import math
import random
import warnings
import platform
import json
import gc

from pathlib import Path
from collections import Counter


# =============================================================================
# 2. NUMERICAL COMPUTATION & DATA PROCESSING
# =============================================================================

import numpy as np
import pandas as pd


# =============================================================================
# 3. DATA VISUALIZATION
# =============================================================================

import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# 4. MACHINE LEARNING — SCIKIT-LEARN
# =============================================================================

import sklearn

from sklearn.datasets import load_wine, fetch_openml

from sklearn.model_selection import (
    train_test_split,
    KFold,
    StratifiedKFold
)

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    LabelEncoder
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_curve,
    auc,
    roc_auc_score
)


# =============================================================================
# 5. DEEP LEARNING — TENSORFLOW & KERAS
# =============================================================================

import tensorflow as tf

from tensorflow.keras.models import (
    Sequential,
    Model,
    load_model
)

from tensorflow.keras.layers import (
    Dense,
    Input,
    Flatten,
    Dropout,
    Conv2D,
    MaxPooling2D,
    GlobalAveragePooling2D,
    GRU,
    SimpleRNN,
    LSTM,
    BatchNormalization
)

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from tensorflow.keras.optimizers import (
    Adam,
    SGD,
    RMSprop
)

from tensorflow.keras.losses import (
    BinaryCrossentropy,
    CategoricalCrossentropy,
    SparseCategoricalCrossentropy,
    MeanSquaredError
)


# =============================================================================
# 6. PYTORCH — TRANSFORMER MODEL SUPPORT
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    Dataset,
    DataLoader
)


# =============================================================================
# 7. COMPUTER VISION — OPENCV
# =============================================================================

import cv2


# =============================================================================
# 8. NATURAL LANGUAGE PROCESSING — HUGGING FACE TRANSFORMERS
# =============================================================================

import transformers

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForQuestionAnswering,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    set_seed
)


# =============================================================================
# 9. JUPYTER NOTEBOOK DISPLAY
# =============================================================================

from IPython.display import (
    display,
    HTML,
    Markdown
)


# =============================================================================
# 10. REPRODUCIBILITY & RANDOM SEED CONFIGURATION
# =============================================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =============================================================================
# 11. VISUALIZATION STYLE CONFIGURATION
# =============================================================================

sns.set_theme(
    style="whitegrid",
    palette="deep"
)

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["savefig.dpi"] = 300


# =============================================================================
# 12. WARNING & NUMERICAL DISPLAY CONFIGURATION
# =============================================================================

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)

np.set_printoptions(
    precision=4,
    suppress=True
)

# Suppress the non-critical Windows Hugging Face symlink cache warning.
# Caching still works, but may use additional disk space.
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


# =============================================================================
# 13. PROJECT DIRECTORY CONFIGURATION
# =============================================================================

PROJECT_DIR = Path("deep_learning_practical_exam_set_c")

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
REPORT_DIR = PROJECT_DIR / "reports"

for directory in [
    PROJECT_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    REPORT_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# =============================================================================
# 14. EXECUTION DEVICE CONFIGURATION
# =============================================================================

# TensorFlow device
TF_DEVICES = tf.config.list_physical_devices()

# PyTorch device
TORCH_DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Hugging Face pipeline device
HF_DEVICE = 0 if torch.cuda.is_available() else -1


# =============================================================================
# 15. MASTER IMPORTS & ENVIRONMENT VERIFICATION
# =============================================================================

display(HTML("""
<div style="
    background: linear-gradient(135deg, #064e3b, #047857);
    color: white;
    padding: 30px;
    border-radius: 16px;
    font-family: Arial, sans-serif;
    box-shadow: 0 6px 20px rgba(4,120,87,0.25);
">
    <h1 style="text-align:center;">
        MASTER IMPORTS & ENVIRONMENT CONFIGURATION
    </h1>

    <h3 style="text-align:center;color:#a7f3d0;">
        Deep Learning Practical Exam — Set C
    </h3>

    <hr style="border:1px solid #6ee7b7;">

    <p style="font-size:16px;text-align:center;">
        All major libraries and frameworks are initialized
        for the practical experiments.
    </p>

    <ul style="font-size:15px;line-height:2;">
        <li>Core Python Libraries</li>
        <li>NumPy and Pandas</li>
        <li>Matplotlib and Seaborn</li>
        <li>Scikit-learn</li>
        <li>TensorFlow and Keras</li>
        <li>PyTorch</li>
        <li>OpenCV Computer Vision</li>
        <li>Hugging Face Transformers</li>
        <li>Jupyter Notebook Display Utilities</li>
        <li>Reproducibility and Project Configuration</li>
    </ul>

    <hr style="border:1px solid #6ee7b7;">

    <p style="text-align:center;color:#d1fae5;">
        Environment initialization and verification
    </p>
</div>
"""))


# =============================================================================
# 16. LIBRARY VERSION VERIFICATION
# =============================================================================

environment_df = pd.DataFrame({
    "Library": [
        "Python",
        "NumPy",
        "Pandas",
        "Matplotlib",
        "Seaborn",
        "Scikit-learn",
        "TensorFlow",
        "PyTorch",
        "OpenCV",
        "Transformers"
    ],

    "Version": [
        platform.python_version(),
        np.__version__,
        pd.__version__,
        plt.matplotlib.__version__,
        sns.__version__,
        sklearn.__version__,
        tf.__version__,
        torch.__version__,
        cv2.__version__,
        transformers.__version__
    ],

    "Status": [
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully",
        "Loaded Successfully"
    ]
})

display(HTML("""
<h2 style="color:#047857;border-bottom:3px solid #6ee7b7;">
Environment Verification Report
</h2>
"""))

display(environment_df)


# =============================================================================
# 17. EXECUTION DEVICE VERIFICATION
# =============================================================================

print("\n" + "=" * 75)
print("DEEP LEARNING PRACTICAL EXAM — SET C")
print("MASTER IMPORTS & ENVIRONMENT VERIFICATION")
print("=" * 75)

print("\n[OK] Core Python Libraries")
print("[OK] Random Seed Configuration")
print("[OK] NumPy & Pandas")
print("[OK] Matplotlib & Seaborn")
print("[OK] Scikit-learn")
print("[OK] TensorFlow & Keras")
print("[OK] PyTorch")
print("[OK] OpenCV")
print("[OK] Hugging Face Transformers")
print("[OK] Jupyter Display Utilities")
print("[OK] Project Directories")

print("\n" + "-" * 75)
print("EXECUTION ENVIRONMENT")
print("-" * 75)

print("Python Version       :", platform.python_version())
print("TensorFlow Version   :", tf.__version__)
print("PyTorch Version      :", torch.__version__)
print("NumPy Version        :", np.__version__)
print("Pandas Version       :", pd.__version__)
print("OpenCV Version       :", cv2.__version__)
print("Scikit-learn Version :", sklearn.__version__)
print("Transformers Version :", transformers.__version__)

print("TensorFlow Devices   :", TF_DEVICES)
print("PyTorch Device       :", TORCH_DEVICE)
print("HF Pipeline Device   :", HF_DEVICE)
print("Random Seed          :", SEED)

print("\n" + "-" * 75)
print("PROJECT DIRECTORY INFORMATION")
print("-" * 75)

print("Project Directory :", PROJECT_DIR.resolve())
print("Models Directory  :", MODEL_DIR.resolve())
print("Outputs Directory :", OUTPUT_DIR.resolve())
print("Reports Directory :", REPORT_DIR.resolve())

print("\n" + "=" * 75)
print("ALL IMPORTS & ENVIRONMENT CONFIGURED SUCCESSFULLY")
print("=" * 75)




# ========================================================================
# NOTEBOOK CODE CELL 2
# ========================================================================


# ============================================================================
# DEEP LEARNING PRACTICAL EXAM — SET C
# TASK 1: ARTIFICIAL NEURAL NETWORK (ANN) WINE CLASSIFICATION
# ============================================================================
# Student Name : Patel Uren Bhupendrabhai
# Roll Number  : 11396
# Program      : MCA
# Dataset      : Scikit-learn Wine Recognition Dataset
# Framework    : TensorFlow / Keras
# Model Type   : Fully Connected Artificial Neural Network
#
# DATASET INFORMATION
# ----------------------------------------------------------------------------
# Total Samples       : 178
# Input Features      : 13 numerical chemical properties
# Output Classes      : 3 wine categories
# Training Split      : 80%
# Testing Split       : 20%
#
# MODEL ARCHITECTURE
# ----------------------------------------------------------------------------
# Input Layer         : 13 Features
# Hidden Layer 1      : 16 Neurons — ReLU
# Hidden Layer 2      : 8 Neurons  — ReLU
# Output Layer       : 3 Neurons  — Softmax
#
# TRAINING CONFIGURATION
# ----------------------------------------------------------------------------
# Optimizer           : Adam
# Loss Function       : Categorical Crossentropy
# Epochs              : 60
# Batch Size          : 8
# Validation Split    : 20%
# Random State        : 42
#
# IMPLEMENTATION PIPELINE
# ----------------------------------------------------------------------------
# 1. Professional Project Introduction
# 2. Dataset Loading and Inspection
# 3. Exploratory Data Analysis
# 4. Stratified Train-Test Splitting
# 5. Feature Standardization
# 6. One-Hot Encoding
# 7. ANN Model Construction
# 8. Model Training
# 9. Training and Validation Visualization
# 10. Model Evaluation
# 11. Confusion Matrix and Classification Report
# 12. Sample Predictions
# 13. Model Saving
# 14. Final Result Summary
# ============================================================================


# ============================================================================
# 1. PROFESSIONAL PROJECT TITLE & INTRODUCTION
# ============================================================================

display(HTML("""
<div style="
    background: linear-gradient(135deg, #431407, #9a3412, #c2410c);
    color: white;
    padding: 35px;
    border-radius: 18px;
    font-family: Arial, sans-serif;
    box-shadow: 0 8px 24px rgba(124,45,18,0.25);
">

    <div style="
        background: rgba(255,255,255,0.12);
        padding: 8px 18px;
        border-radius: 30px;
        display: inline-block;
        font-size: 13px;
        letter-spacing: 1px;
    ">
        DEEP LEARNING PRACTICAL EXAM • SET C
    </div>

    <h1 style="font-size: 32px; margin-top: 20px;">
        TASK 1 — ANN WINE CLASSIFICATION
    </h1>

    <h2 style="font-weight: normal; color: #fed7aa;">
        Artificial Neural Network for Multiclass Classification
    </h2>

    <p style="font-size: 17px; line-height: 1.8;">
        Dataset Analysis • Data Preprocessing • Neural Network Architecture
        • Model Training • Performance Evaluation
    </p>

    <hr style="border: 1px solid #fdba74; margin: 25px 0;">

    <h3>PROJECT OBJECTIVES</h3>

    <ul style="line-height: 1.9;">
        <li>Load and analyze the Wine Recognition dataset.</li>
        <li>Perform an 80:20 stratified train-test split.</li>
        <li>Standardize the input features without data leakage.</li>
        <li>Convert target labels into one-hot encoded vectors.</li>
        <li>Construct a fully connected Artificial Neural Network.</li>
        <li>Train the network using the Adam optimization algorithm.</li>
        <li>Evaluate classification performance using test data.</li>
        <li>Visualize accuracy, loss and confusion matrix.</li>
        <li>Save the trained model for future prediction.</li>
    </ul>

    <hr style="border: 1px solid #fdba74; margin: 25px 0;">

    <div style="
        background: rgba(255,255,255,0.10);
        padding: 18px;
        border-radius: 10px;
    ">
        <p><b>Student Name:</b> Patel Uren Bhupendrabhai</p>
        <p><b>Roll Number:</b> 11396</p>
        <p><b>Program:</b> MCA</p>
        <p><b>Dataset:</b> Wine Recognition</p>
        <p><b>Framework:</b> TensorFlow / Keras</p>
    </div>

</div>
"""))


# ============================================================================
# 2. DATASET LOADING & INITIAL INSPECTION
# ============================================================================
# PURPOSE:
# Load the Wine Recognition dataset and examine its structure.
#
# INPUT:
# 13 numerical chemical measurements.
#
# TARGET:
# Three wine categories represented by integer labels 0, 1 and 2.
#
# This initial inspection helps understand the dataset before
# applying preprocessing and constructing the neural network.
# ============================================================================

display(HTML("""
<div style="
    background: #fff7ed;
    border-left: 6px solid #ea580c;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #9a3412;">02 | Dataset Loading & Inspection</h2>

    <p>
        The Wine Recognition dataset contains chemical properties
        of wine samples belonging to three different categories.
    </p>

    <p><b>Dataset Samples:</b> 178</p>
    <p><b>Input Features:</b> 13</p>
    <p><b>Target Classes:</b> 3</p>

    <p>
        The dataset is inspected using NumPy and Pandas to understand
        its dimensions, class distribution and statistical properties.
    </p>
</div>
"""))

wine_data = load_wine()

X = wine_data.data
y = wine_data.target

feature_names = wine_data.feature_names
class_names = wine_data.target_names

wine_df = pd.DataFrame(
    X,
    columns=feature_names
)

wine_df["Wine_Class"] = y

print("=" * 80)
print("WINE RECOGNITION DATASET — INITIAL ANALYSIS")
print("=" * 80)

print("\nDataset Shape      :", X.shape)
print("Total Samples      :", X.shape[0])
print("Input Features     :", X.shape[1])
print("Output Classes     :", len(class_names))

print("\nFeature Names:")
print(feature_names)

print("\nClass Names:")
print(class_names)

print("\nClass Distribution:")
print(wine_df["Wine_Class"].value_counts().sort_index())

print("\nFirst Five Records:")
display(wine_df.head())

print("\nStatistical Summary:")
display(wine_df.describe().T)


# ============================================================================
# 3. EXPLORATORY DATA ANALYSIS — EDA
# ============================================================================
# PURPOSE:
# Explore class distribution and selected feature relationships.
#
# VISUALIZATION 1:
# Bar chart representing the number of samples in each wine class.
#
# VISUALIZATION 2:
# Scatter plot showing the relationship between alcohol and color intensity.
#
# EDA helps identify visible patterns and understand the dataset
# before model training.
# ============================================================================

display(HTML("""
<div style="
    background: #f0fdf4;
    border-left: 6px solid #16a34a;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #166534;">03 | Exploratory Data Analysis</h2>

    <p>
        Exploratory Data Analysis examines the dataset through
        statistical summaries and graphical representations.
    </p>

    <ul>
        <li>Analyze the distribution of wine categories.</li>
        <li>Examine the relationship between chemical features.</li>
        <li>Identify patterns that may help distinguish wine classes.</li>
    </ul>
</div>
"""))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Class distribution visualization
sns.countplot(
    data=wine_df,
    x="Wine_Class",
    hue="Wine_Class",
    palette="Set2",
    legend=False,
    ax=axes[0]
)

axes[0].set_title(
    "Distribution of Wine Classes",
    fontsize=16,
    fontweight="bold"
)

axes[0].set_xlabel("Wine Class")
axes[0].set_ylabel("Number of Samples")

# Feature relationship visualization
sns.scatterplot(
    data=wine_df,
    x="alcohol",
    y="color_intensity",
    hue="Wine_Class",
    palette="Set1",
    s=90,
    ax=axes[1]
)

axes[1].set_title(
    "Alcohol vs Color Intensity",
    fontsize=16,
    fontweight="bold"
)

axes[1].set_xlabel("Alcohol Content")
axes[1].set_ylabel("Color Intensity")

plt.tight_layout()
plt.show()


# ============================================================================
# 4. TRAIN-TEST SPLITTING & FEATURE STANDARDIZATION
# ============================================================================
# PURPOSE:
# Separate data into training and testing subsets.
#
# TRAINING DATA:
# 80% of the original dataset.
#
# TESTING DATA:
# 20% of the original dataset.
#
# STRATIFICATION:
# Maintains class proportions in both training and testing datasets.
#
# STANDARDIZATION:
# StandardScaler transforms features to approximately zero mean
# and unit variance.
#
# DATA LEAKAGE PREVENTION:
# The scaler is fitted ONLY on training data.
# Test data is transformed using the training-fitted scaler.
# ============================================================================

display(HTML("""
<div style="
    background: #eff6ff;
    border-left: 6px solid #2563eb;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #1d4ed8;">04 | Data Preprocessing</h2>

    <p>
        The dataset is divided into training and testing subsets
        using stratified sampling.
    </p>

    <p>
        StandardScaler is fitted using the training data and
        subsequently applied to the testing data.
    </p>

    <p style="color: #1e40af;">
        <b>Important:</b> Test data is not used during scaler fitting,
        preventing information leakage.
    </p>
</div>
"""))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# One-hot encode the target classes
y_train_onehot = to_categorical(
    y_train,
    num_classes=3
)

y_test_onehot = to_categorical(
    y_test,
    num_classes=3
)

print("=" * 80)
print("PREPROCESSING RESULTS")
print("=" * 80)

print("Training Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])

print("\nTraining Feature Shape :", X_train_scaled.shape)
print("Testing Feature Shape  :", X_test_scaled.shape)

print("\nTraining Target Shape :", y_train_onehot.shape)
print("Testing Target Shape  :", y_test_onehot.shape)

print("\nStandardized Training Feature Mean:")
print(np.mean(X_train_scaled, axis=0))

print("\nStandardized Training Feature Standard Deviation:")
print(np.std(X_train_scaled, axis=0))


# ============================================================================
# 5. ARTIFICIAL NEURAL NETWORK — MODEL ARCHITECTURE
# ============================================================================
# ARCHITECTURE:
#
# Input Layer      : 13 Features
# Hidden Layer 1   : 16 Neurons, ReLU Activation
# Hidden Layer 2   : 8 Neurons, ReLU Activation
# Output Layer     : 3 Neurons, Softmax Activation
#
# ReLU:
# Introduces non-linearity and allows the network to learn
# complex relationships between input features.
#
# Softmax:
# Converts the final layer outputs into class probabilities.
#
# ADAM:
# Adaptive optimization algorithm used to update network weights.
#
# CATEGORICAL CROSSENTROPY:
# Measures the prediction error for one-hot encoded multiclass labels.
# ============================================================================

display(HTML("""
<div style="
    background: #f5f3ff;
    border-left: 6px solid #7c3aed;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #5b21b6;">05 | ANN Model Architecture</h2>

    <p>
        A fully connected Artificial Neural Network is constructed
        to classify wine samples into three categories.
    </p>

    <div style="
        background: white;
        padding: 18px;
        border-radius: 10px;
        text-align: center;
        color: #312e81;
        font-weight: bold;
        line-height: 2;
    ">
        INPUT — 13 FEATURES<br>
        ↓<br>
        DENSE — 16 NEURONS — ReLU<br>
        ↓<br>
        DENSE — 8 NEURONS — ReLU<br>
        ↓<br>
        OUTPUT — 3 NEURONS — Softmax
    </div>

    <p>
        The model is compiled using Adam optimization and
        categorical crossentropy loss.
    </p>
</div>
"""))

ann_wine_model = Sequential([
    Input(shape=(13,), name="Input_Layer"),

    Dense(
        16,
        activation="relu",
        name="Hidden_Layer_1"
    ),

    Dense(
        8,
        activation="relu",
        name="Hidden_Layer_2"
    ),

    Dense(
        3,
        activation="softmax",
        name="Output_Layer"
    )
])

ann_wine_model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nANN MODEL SUMMARY")
print("=" * 80)

ann_wine_model.summary()


# ============================================================================
# 6. ANN MODEL TRAINING
# ============================================================================
# TRAINING PARAMETERS:
# Epochs           : 60
# Batch Size       : 8
# Validation Split : 20%
# Optimizer        : Adam
#
# The model learns patterns from standardized training features.
# Validation data monitors learning performance during training.
# ============================================================================

display(HTML("""
<div style="
    background: #ecfdf5;
    border-left: 6px solid #059669;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #047857;">06 | ANN Model Training</h2>

    <p>
        The neural network is trained for 60 epochs using
        a batch size of 8.
    </p>

    <p>
        A 20% validation subset is used to monitor the model's
        performance during training.
    </p>
</div>
"""))

start_time = time.time()

ann_wine_history = ann_wine_model.fit(
    X_train_scaled,
    y_train_onehot,
    epochs=60,
    batch_size=8,
    validation_split=0.20,
    verbose=1
)

ann_wine_training_time = time.time() - start_time

print("\nTraining Time:",
      round(ann_wine_training_time, 2),
      "seconds")


# ============================================================================
# 7. TRAINING & VALIDATION PERFORMANCE VISUALIZATION
# ============================================================================
# ACCURACY GRAPH:
# Shows classification accuracy over training epochs.
#
# LOSS GRAPH:
# Shows prediction error over training epochs.
#
# INTERPRETATION:
# Increasing accuracy and decreasing loss generally indicate learning.
# Divergence between training and validation curves may indicate
# overfitting or poor generalization.
# ============================================================================

display(HTML("""
<div style="
    background: #fdf2f8;
    border-left: 6px solid #db2777;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #9d174d;">07 | Training Performance Analysis</h2>

    <p>
        Training and validation curves are plotted to evaluate
        model learning behavior and generalization.
    </p>

    <ul>
        <li>Accuracy measures the proportion of correct predictions.</li>
        <li>Loss measures the prediction error.</li>
        <li>Validation curves help detect possible overfitting.</li>
    </ul>
</div>
"""))

history_df = pd.DataFrame(
    ann_wine_history.history
)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Accuracy visualization
axes[0].plot(
    history_df["accuracy"],
    label="Training Accuracy",
    linewidth=2.5
)

axes[0].plot(
    history_df["val_accuracy"],
    label="Validation Accuracy",
    linewidth=2.5
)

axes[0].set_title(
    "ANN Accuracy Over Epochs",
    fontsize=16,
    fontweight="bold"
)

axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss visualization
axes[1].plot(
    history_df["loss"],
    label="Training Loss",
    linewidth=2.5
)

axes[1].plot(
    history_df["val_loss"],
    label="Validation Loss",
    linewidth=2.5
)

axes[1].set_title(
    "ANN Loss Over Epochs",
    fontsize=16,
    fontweight="bold"
)

axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================================
# 8. FINAL MODEL EVALUATION
# ============================================================================
# Evaluate the trained model using the held-out test dataset.
#
# METRICS:
# Accuracy     : Overall correct classification proportion.
# Precision    : Correct positive predictions among predicted positives.
# Recall       : Correct positive predictions among actual positives.
# F1-Score     : Harmonic mean of precision and recall.
#
# The test dataset is not used for model training.
# ============================================================================

display(HTML("""
<div style="
    background: #fff7ed;
    border-left: 6px solid #ea580c;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #9a3412;">08 | Final Model Evaluation</h2>

    <p>
        The trained ANN is evaluated on unseen testing samples
        to measure classification performance.
    </p>

    <p>
        Accuracy, precision, recall, F1-score and the
        classification report provide a comprehensive evaluation.
    </p>
</div>
"""))

test_loss, test_accuracy = ann_wine_model.evaluate(
    X_test_scaled,
    y_test_onehot,
    verbose=0
)

y_pred_prob = ann_wine_model.predict(
    X_test_scaled,
    verbose=0
)

y_pred = np.argmax(
    y_pred_prob,
    axis=1
)

print("=" * 80)
print("ANN WINE CLASSIFICATION — TEST RESULTS")
print("=" * 80)

print("Test Loss     :", round(test_loss, 4))
print("Test Accuracy :", round(test_accuracy, 4))
print("Test Accuracy :", round(test_accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print("-" * 80)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================================
# 9. CONFUSION MATRIX VISUALIZATION
# ============================================================================
# A confusion matrix compares actual labels with predicted labels.
#
# Diagonal values:
# Correctly classified samples.
#
# Off-diagonal values:
# Misclassified samples.
# ============================================================================

display(HTML("""
<div style="
    background: #eff6ff;
    border-left: 6px solid #2563eb;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #1d4ed8;">09 | Confusion Matrix</h2>

    <p>
        The confusion matrix visualizes the number of correctly
        and incorrectly classified samples for each wine class.
    </p>
</div>
"""))

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=1,
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    "ANN Wine Classification — Confusion Matrix",
    fontsize=17,
    fontweight="bold"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.show()


# ============================================================================
# 10. SAMPLE PREDICTION DEMONSTRATION
# ============================================================================
# Demonstrate classification using unseen testing samples.
#
# The model returns three probability values for each input record.
# The class with the highest probability is selected as the prediction.
# ============================================================================

display(HTML("""
<div style="
    background: #f0fdf4;
    border-left: 6px solid #16a34a;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #166534;">10 | Sample Prediction Demonstration</h2>

    <p>
        The trained ANN predicts wine categories for unseen
        test samples and displays the prediction confidence.
    </p>
</div>
"""))

sample_count = min(5, len(X_test))

sample_probabilities = ann_wine_model.predict(
    X_test_scaled[:sample_count],
    verbose=0
)

sample_predictions = np.argmax(
    sample_probabilities,
    axis=1
)

sample_confidence = np.max(
    sample_probabilities,
    axis=1
)

prediction_df = pd.DataFrame({
    "Actual Class": y_test[:sample_count],

    "Predicted Class": sample_predictions,

    "Actual Wine": [
        class_names[i]
        for i in y_test[:sample_count]
    ],

    "Predicted Wine": [
        class_names[i]
        for i in sample_predictions
    ],

    "Prediction Confidence": sample_confidence,

    "Correct Prediction": (
        y_test[:sample_count] == sample_predictions
    )
})

display(prediction_df)


# ============================================================================
# 11. SAVE TRAINED ANN MODEL
# ============================================================================
# Save the trained neural network for future use.
#
# Saved model contains:
# - Network architecture
# - Trained weights
# - Model configuration
# - Optimizer state, where supported by the saving format
#
# The fitted StandardScaler must also be retained for preprocessing
# future input samples in the same manner as the training data.
# ============================================================================

display(HTML("""
<div style="
    background: #f5f3ff;
    border-left: 6px solid #7c3aed;
    padding: 22px;
    border-radius: 12px;
    font-family: Arial, sans-serif;
">
    <h2 style="color: #5b21b6;">11 | Model Saving & Persistence</h2>

    <p>
        The trained ANN is saved to the project models directory.
        The scaler is also saved to ensure consistent preprocessing
        during future inference.
    </p>
</div>
"""))

ann_model_path = MODEL_DIR / "ann_wine_model.h5"

scaler_path = MODEL_DIR / "ann_wine_scaler.pkl"

ann_wine_model.save(
    ann_model_path
)

import joblib

joblib.dump(
    scaler,
    scaler_path
)

print("=" * 80)
print("MODEL SAVING COMPLETED")
print("=" * 80)

print("ANN Model Path :", ann_model_path.resolve())
print("Scaler Path    :", scaler_path.resolve())


# ============================================================================
# 12. FINAL TASK SUMMARY & RESULT DASHBOARD
# ============================================================================
# Summarize the model configuration and final evaluation results.
#
# NOTE:
# Accuracy is based on actual model execution and is not guaranteed
# to reach a fixed target on every train-test split.
# ============================================================================

display(HTML("""
<div style="
    background: linear-gradient(135deg, #14532d, #166534, #047857);
    color: white;
    padding: 28px;
    border-radius: 16px;
    font-family: Arial, sans-serif;
">
    <h1> TASK 1 — COMPLETED </h1>

    <h2 style="font-weight:normal; color:#bbf7d0;">
        ANN Wine Classification
    </h2>

    <p>
        Dataset preprocessing, ANN construction, training,
        evaluation, visualization and model saving have been completed.
    </p>

    <hr style="border:1px solid #86efac;">

    <h3>Implementation Summary</h3>

    <ul style="line-height:1.9;">
        <li>Wine Recognition dataset successfully loaded.</li>
        <li>Stratified train-test split performed.</li>
        <li>Feature standardization completed.</li>
        <li>One-hot encoding completed.</li>
        <li>ANN model trained for 60 epochs.</li>
        <li>Accuracy and loss curves generated.</li>
        <li>Classification report and confusion matrix generated.</li>
        <li>Sample predictions demonstrated.</li>
        <li>Trained model and scaler saved.</li>
    </ul>
</div>
"""))

task1_results = pd.DataFrame({
    "Evaluation Metric": [
        "Dataset Samples",
        "Input Features",
        "Output Classes",
        "Training Samples",
        "Testing Samples",
        "ANN Architecture",
        "Epochs",
        "Batch Size",
        "Test Accuracy",
        "Test Loss",
        "Training Time"
    ],

    "Result": [
        X.shape[0],
        X.shape[1],
        len(class_names),
        X_train.shape[0],
        X_test.shape[0],
        "13 → 16 → 8 → 3",
        60,
        8,
        f"{test_accuracy * 100:.2f}%",
        round(test_loss, 4),
        f"{ann_wine_training_time:.2f} seconds"
    ]
})

display(task1_results)

print("\nTASK 1 SUCCESSFULLY EXECUTED.")
print("Student Name : Patel Uren Bhupendrabhai")
print("Roll Number  : 11396")
print("Program      : MCA")
print("Model        :", ann_model_path.resolve())




# ========================================================================
# NOTEBOOK CODE CELL 3
# ========================================================================


# ============================================================================
# DEEP LEARNING PRACTICAL EXAM — SET C
# TASK 2: OPENCV IMAGE PROCESSING AND FACE DETECTION
# ============================================================================
#
# ADVANCED PROFESSIONAL VERSION
#
# OBJECTIVES:
# 1. Load and inspect five input images.
# 2. Resize images to 256 x 256 pixels.
# 3. Convert BGR images into HSV color space.
# 4. Visualize Hue, Saturation and Value channels.
# 5. Perform HSV-based GREEN color segmentation.
# 6. Apply morphological opening and closing.
# 7. Measure segmentation coverage.
# 8. Detect edges using Sobel X, Sobel Y and gradient magnitude.
# 9. Detect frontal faces using Haar Cascade Classifier.
# 10. Generate professional visual comparison dashboards.
# 11. Measure image processing performance.
# 12. Save processed images, charts, CSV reports and summary.
# 13. Verify saved output artifacts.
# 14. Generate automatic technical interpretation and conclusion.
#
# NOTE:
# All required libraries are imported in the Master Imports cell.
# No imports are repeated in this task.
# ============================================================================


# -------------------------- 01. PROJECT CONFIGURATION ------------------------

PROJECT_DIR = Path.cwd()

IMAGE_DIR = Path(
    r"C:\Users\urenp\OneDrive\Desktop\images"
)

OUTPUT_DIR = Path(
    r"C:\Users\urenp\outputs\task2_opencv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Separate folders for generated artifacts.
RESIZED_DIR = OUTPUT_DIR / "resized"
HSV_DIR = OUTPUT_DIR / "hsv"
SEGMENTATION_DIR = OUTPUT_DIR / "segmentation"
MORPHOLOGY_DIR = OUTPUT_DIR / "morphology"
EDGES_DIR = OUTPUT_DIR / "edges"
FACES_DIR = OUTPUT_DIR / "faces"
REPORTS_DIR = OUTPUT_DIR / "reports"

for folder in [
    RESIZED_DIR,
    HSV_DIR,
    SEGMENTATION_DIR,
    MORPHOLOGY_DIR,
    EDGES_DIR,
    FACES_DIR,
    REPORTS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (256, 256)
EXPECTED_IMAGE_COUNT = 5

# HSV thresholds for GREEN color segmentation.
# OpenCV Hue range: 0 to 179.
LOWER_HSV = np.array([35, 40, 40], dtype=np.uint8)
UPPER_HSV = np.array([85, 255, 255], dtype=np.uint8)

# Morphological structuring element.
MORPH_KERNEL = np.ones((5, 5), dtype=np.uint8)

# Haar Cascade parameters.
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (30, 30)

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# -------------------------- 02. PROFESSIONAL TITLE ---------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1d4ed8,#0284c7);
    padding:30px;
    border-radius:15px;
    color:white;
    text-align:center;
    margin-bottom:20px;
    box-shadow:0 5px 18px rgba(0,0,0,0.18);
">
    <h1 style="margin:0;font-size:30px;">
        TASK 2 — OPENCV IMAGE PROCESSING
    </h1>
    <h3 style="font-weight:400;margin-top:12px;">
        Image Transformation • Color Segmentation • Edge Detection
    </h3>
    <p style="margin-bottom:0;">
        Haar Cascade Face Detection | Five Image Analysis
    </p>
    <p style="margin-top:12px;font-size:13px;">
        Advanced Image Processing and Performance Analysis
    </p>
</div>
"""))

display(HTML("""
<div style="
    background:#eff6ff;
    border-left:5px solid #2563eb;
    padding:18px;
    border-radius:8px;
    color:#1e3a8a;
">
    <h3>PROJECT OBJECTIVES</h3>
    <ul>
        <li>Load and inspect five images.</li>
        <li>Resize images to 256 × 256 pixels.</li>
        <li>Convert BGR images into HSV color space.</li>
        <li>Visualize Hue, Saturation and Value channels.</li>
        <li>Perform HSV-based color segmentation.</li>
        <li>Apply morphological opening and closing.</li>
        <li>Measure segmentation coverage and noise reduction.</li>
        <li>Extract edges using Sobel X, Sobel Y and combined gradients.</li>
        <li>Detect frontal faces using Haar Cascade.</li>
        <li>Measure processing time and generate performance reports.</li>
        <li>Save processed images, comparison plots and reports.</li>
    </ul>
</div>
"""))


# -------------------------- 03. IMAGE LOADING -------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
03 | Image Loading and Inspection
</h2>
"""))

print("Notebook Directory :", PROJECT_DIR)
print("Image Directory   :", IMAGE_DIR)
print("Output Directory  :", OUTPUT_DIR)

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image folder does not exist:\n{IMAGE_DIR}\n"
        "Please verify the folder path."
    )

image_paths = sorted([
    path for path in IMAGE_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
])

if len(image_paths) < EXPECTED_IMAGE_COUNT:
    raise FileNotFoundError(
        f"Task 2 requires five images, but found {len(image_paths)}.\n"
        f"Image directory: {IMAGE_DIR}"
    )

image_paths = image_paths[:EXPECTED_IMAGE_COUNT]

loaded_images = []

for image_path in image_paths:

    image = cv2.imread(str(image_path))

    if image is None:
        print("WARNING: Could not read:", image_path.name)
        continue

    loaded_images.append({
        "name": image_path.name,
        "path": image_path,
        "original": image
    })

if len(loaded_images) != EXPECTED_IMAGE_COUNT:
    raise RuntimeError(
        f"Expected five readable images, loaded {len(loaded_images)}."
    )

print(f"\nSuccessfully loaded {len(loaded_images)} images.")


# -------------------------- 04. IMAGE METADATA -------------------------------

metadata_records = []

for item in loaded_images:

    image = item["original"]

    metadata_records.append({
        "Image": item["name"],
        "Width": image.shape[1],
        "Height": image.shape[0],
        "Channels": image.shape[2],
        "Data Type": str(image.dtype),
        "File Size (KB)": round(
            item["path"].stat().st_size / 1024, 2
        ),
        "Aspect Ratio": round(
            image.shape[1] / image.shape[0], 3
        )
    })

metadata_df = pd.DataFrame(metadata_records)

display(HTML("""
<h3 style="color:#334155;">Image Metadata Report</h3>
<p>
Original dimensions, channel count, data type, file size
and aspect ratio are recorded for all five images.
</p>
"""))

display(metadata_df)

metadata_df.to_csv(
    REPORTS_DIR / "image_metadata.csv",
    index=False
)


# -------------------------- 05. ORIGINAL IMAGE GALLERY -----------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
05 | Original Image Gallery
</h2>
<p>Visual inspection of the five input images before processing.</p>
"""))

fig, axes = plt.subplots(
    1, EXPECTED_IMAGE_COUNT,
    figsize=(20, 5)
)

for index, item in enumerate(loaded_images):

    axes[index].imshow(
        cv2.cvtColor(item["original"], cv2.COLOR_BGR2RGB)
    )

    axes[index].set_title(
        item["name"],
        fontsize=9
    )

    axes[index].axis("off")

plt.suptitle(
    "ORIGINAL INPUT IMAGES",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

gallery_path = OUTPUT_DIR / "original_image_gallery.png"

plt.savefig(
    gallery_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 06. IMAGE PROCESSING PIPELINE --------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
06 | Image Processing Pipeline
</h2>
<p>
Each image is resized, converted to HSV, segmented using a color mask,
cleaned using morphological operations and analyzed using Sobel gradients.
Processing time and segmentation coverage are also measured.
</p>
"""))

processed_images = []

for item in loaded_images:

    start_time = cv2.getTickCount()

    original = item["original"]

    # STEP 1: Resize image.
    resized = cv2.resize(
        original,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    # STEP 2: Convert BGR to HSV.
    hsv = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2HSV
    )

    # STEP 3: Extract HSV channels.
    hue_channel = hsv[:, :, 0]
    saturation_channel = hsv[:, :, 1]
    value_channel = hsv[:, :, 2]

    # STEP 4: Generate GREEN color mask.
    color_mask = cv2.inRange(
        hsv,
        LOWER_HSV,
        UPPER_HSV
    )

    # STEP 5: Apply mask to the image.
    masked_image = cv2.bitwise_and(
        resized,
        resized,
        mask=color_mask
    )

    # STEP 6: Morphological opening.
    morph_open = cv2.morphologyEx(
        color_mask,
        cv2.MORPH_OPEN,
        MORPH_KERNEL
    )

    # STEP 7: Morphological closing.
    morph_close = cv2.morphologyEx(
        morph_open,
        cv2.MORPH_CLOSE,
        MORPH_KERNEL
    )

    # STEP 8: Apply cleaned mask to the image.
    cleaned_segment = cv2.bitwise_and(
        resized,
        resized,
        mask=morph_close
    )

    # STEP 9: Convert to grayscale.
    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    # STEP 10: Sobel X.
    sobel_x = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    # STEP 11: Sobel Y.
    sobel_y = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    # STEP 12: Convert gradients to display images.
    sobel_x_display = cv2.convertScaleAbs(sobel_x)
    sobel_y_display = cv2.convertScaleAbs(sobel_y)

    # STEP 13: Combined gradient magnitude.
    gradient_magnitude = cv2.magnitude(
        sobel_x,
        sobel_y
    )

    combined_edges = cv2.convertScaleAbs(
        gradient_magnitude
    )

    # STEP 14: Segmentation coverage.
    total_pixels = color_mask.size

    selected_pixels = cv2.countNonZero(color_mask)

    cleaned_pixels = cv2.countNonZero(morph_close)

    segmentation_percentage = (
        selected_pixels / total_pixels
    ) * 100

    cleaned_percentage = (
        cleaned_pixels / total_pixels
    ) * 100

    # STEP 15: Processing time.
    processing_time = (
        cv2.getTickCount() - start_time
    ) / cv2.getTickFrequency()

    processed_images.append({
        "name": item["name"],
        "path": item["path"],
        "original": original,
        "resized": resized,
        "hsv": hsv,
        "hue": hue_channel,
        "saturation": saturation_channel,
        "value": value_channel,
        "mask": color_mask,
        "masked": masked_image,
        "morph_open": morph_open,
        "morph_close": morph_close,
        "cleaned_segment": cleaned_segment,
        "gray": gray,
        "sobel_x": sobel_x_display,
        "sobel_y": sobel_y_display,
        "gradient_magnitude": gradient_magnitude,
        "combined_edges": combined_edges,
        "selected_pixels": selected_pixels,
        "cleaned_pixels": cleaned_pixels,
        "segmentation_percentage": segmentation_percentage,
        "cleaned_percentage": cleaned_percentage,
        "processing_time": processing_time
    })

print("Image processing completed successfully.")


# -------------------------- 07. HSV CHANNEL VISUALIZATION --------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
07 | HSV Color Space Analysis
</h2>
<p>
HSV separates color information into Hue, Saturation and Value.
Visualizing each channel helps explain how color segmentation works.
</p>
"""))

fig, axes = plt.subplots(
    EXPECTED_IMAGE_COUNT,
    4,
    figsize=(16, 15)
)

hsv_titles = [
    "Original Image",
    "Hue Channel",
    "Saturation Channel",
    "Value Channel"
]

for col, title in enumerate(hsv_titles):
    axes[0, col].set_title(
        title,
        fontsize=11,
        fontweight="bold"
    )

for row, item in enumerate(processed_images):

    hsv_images = [
        cv2.cvtColor(item["resized"], cv2.COLOR_BGR2RGB),
        item["hue"],
        item["saturation"],
        item["value"]
    ]

    for col, img in enumerate(hsv_images):

        axes[row, col].imshow(
            img,
            cmap="gray" if img.ndim == 2 else None
        )

        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(
        item["name"],
        fontsize=9
    )

plt.suptitle(
    "HSV COLOR CHANNEL VISUALIZATION",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

hsv_comparison_path = OUTPUT_DIR / "hsv_channel_comparison.png"

plt.savefig(
    hsv_comparison_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 08. HSV COLOR SEGMENTATION -----------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
08 | HSV Color Segmentation
</h2>
<p>
The configured HSV thresholds select GREEN regions.
White pixels in the binary mask represent selected regions.
Black pixels represent excluded regions.
</p>
"""))

print("HSV Segmentation Configuration")
print("--------------------------------")
print("Lower HSV Bound:", LOWER_HSV.tolist())
print("Upper HSV Bound:", UPPER_HSV.tolist())
print("Selected Color : GREEN")

fig, axes = plt.subplots(
    EXPECTED_IMAGE_COUNT,
    4,
    figsize=(16, 15)
)

segmentation_titles = [
    "Original Image",
    "HSV Color Mask",
    "Masked Image",
    "Cleaned Segmentation"
]

for col, title in enumerate(segmentation_titles):
    axes[0, col].set_title(
        title,
        fontsize=11,
        fontweight="bold"
    )

for row, item in enumerate(processed_images):

    images_to_show = [
        cv2.cvtColor(item["resized"], cv2.COLOR_BGR2RGB),
        item["mask"],
        cv2.cvtColor(item["masked"], cv2.COLOR_BGR2RGB),
        cv2.cvtColor(item["cleaned_segment"], cv2.COLOR_BGR2RGB)
    ]

    for col, img in enumerate(images_to_show):

        axes[row, col].imshow(
            img,
            cmap="gray" if img.ndim == 2 else None
        )

        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(
        item["name"],
        fontsize=9
    )

plt.suptitle(
    "HSV COLOR SEGMENTATION AND CLEANED RESULTS",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

segmentation_path = OUTPUT_DIR / "hsv_segmentation_comparison.png"

plt.savefig(
    segmentation_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 09. SEGMENTATION COVERAGE ANALYSIS ---------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
09 | Segmentation Coverage Analysis
</h2>
<p>
This analysis measures the percentage of pixels selected by the HSV mask
before and after morphological cleaning.
</p>
"""))

coverage_records = []

for item in processed_images:

    coverage_records.append({
        "Image": item["name"],
        "Selected Pixels": item["selected_pixels"],
        "Cleaned Pixels": item["cleaned_pixels"],
        "Original Mask Coverage (%)": round(
            item["segmentation_percentage"], 2
        ),
        "Cleaned Mask Coverage (%)": round(
            item["cleaned_percentage"], 2
        )
    })

coverage_df = pd.DataFrame(coverage_records)

display(coverage_df)

coverage_df.to_csv(
    REPORTS_DIR / "segmentation_coverage.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(12, 6))

x_positions = np.arange(len(coverage_df))

bar_width = 0.35

ax.bar(
    x_positions - bar_width / 2,
    coverage_df["Original Mask Coverage (%)"],
    bar_width,
    label="Original Mask"
)

ax.bar(
    x_positions + bar_width / 2,
    coverage_df["Cleaned Mask Coverage (%)"],
    bar_width,
    label="Cleaned Mask"
)

ax.set_title(
    "HSV SEGMENTATION COVERAGE BEFORE AND AFTER MORPHOLOGY",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Image")
ax.set_ylabel("Selected Pixels (%)")

ax.set_xticks(x_positions)

ax.set_xticklabels(
    [f"Image {i+1}" for i in range(len(coverage_df))]
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

coverage_chart_path = OUTPUT_DIR / "segmentation_coverage_chart.png"

plt.savefig(
    coverage_chart_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 10. MORPHOLOGICAL OPERATIONS ---------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
10 | Morphological Noise Reduction
</h2>
<p>
Opening removes small foreground noise using erosion followed by dilation.
Closing fills small holes and gaps using dilation followed by erosion.
</p>
"""))

fig, axes = plt.subplots(
    EXPECTED_IMAGE_COUNT,
    4,
    figsize=(15, 14)
)

morph_titles = [
    "Original Mask",
    "Opening",
    "Closing",
    "Final Segmented Image"
]

for col, title in enumerate(morph_titles):
    axes[0, col].set_title(
        title,
        fontsize=11,
        fontweight="bold"
    )

for row, item in enumerate(processed_images):

    morph_images = [
        item["mask"],
        item["morph_open"],
        item["morph_close"],
        cv2.cvtColor(
            item["cleaned_segment"],
            cv2.COLOR_BGR2RGB
        )
    ]

    for col, img in enumerate(morph_images):

        axes[row, col].imshow(
            img,
            cmap="gray" if img.ndim == 2 else None
        )

        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(
        item["name"],
        fontsize=9
    )

plt.suptitle(
    "MORPHOLOGICAL OPENING AND CLOSING",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

morphology_path = OUTPUT_DIR / "morphological_comparison.png"

plt.savefig(
    morphology_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 11. SOBEL EDGE DETECTION -------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
11 | Sobel Edge Detection
</h2>
<p>
Sobel X calculates the image intensity derivative in the X direction
and emphasizes vertical edges.
Sobel Y calculates the derivative in the Y direction and emphasizes
horizontal edges.
The combined gradient represents overall edge strength.
</p>
"""))

display(HTML("""
<div style="
    background:#f8fafc;
    padding:16px;
    border-left:5px solid #2563eb;
    border-radius:8px;
">
    <h3>Combined Gradient Magnitude</h3>
    <p style="font-size:20px;text-align:center;">
        G = √(Gx² + Gy²)
    </p>
    <p>
        Gx represents the Sobel X gradient.
        Gy represents the Sobel Y gradient.
        The magnitude combines both directional gradients.
    </p>
</div>
"""))

fig, axes = plt.subplots(
    EXPECTED_IMAGE_COUNT,
    4,
    figsize=(16, 15)
)

edge_titles = [
    "Grayscale",
    "Sobel X",
    "Sobel Y",
    "Combined Gradient"
]

for col, title in enumerate(edge_titles):
    axes[0, col].set_title(
        title,
        fontsize=11,
        fontweight="bold"
    )

for row, item in enumerate(processed_images):

    edge_images = [
        item["gray"],
        item["sobel_x"],
        item["sobel_y"],
        item["combined_edges"]
    ]

    for col, img in enumerate(edge_images):

        axes[row, col].imshow(
            img,
            cmap="gray"
        )

        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(
        item["name"],
        fontsize=9
    )

plt.suptitle(
    "SOBEL EDGE DETECTION — FIVE IMAGE ANALYSIS",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

sobel_path = OUTPUT_DIR / "sobel_edge_comparison.png"

plt.savefig(
    sobel_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 12. HAAR CASCADE FACE DETECTION ------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
12 | Haar Cascade Face Detection
</h2>
<p>
The pretrained Haar Cascade classifier detects frontal face patterns
in grayscale images. Histogram equalization is used to improve
grayscale contrast before detection.
</p>
"""))

cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(
    cascade_path
)

if face_detector.empty():
    raise RuntimeError(
        "Haar Cascade XML classifier could not be loaded."
    )

print("Haar Cascade Configuration")
print("--------------------------------")
print("Classifier:", cascade_path)
print("Scale Factor:", HAAR_SCALE_FACTOR)
print("Minimum Neighbors:", HAAR_MIN_NEIGHBORS)
print("Minimum Face Size:", HAAR_MIN_SIZE)

face_detection_results = []

face_fig, face_axes = plt.subplots(
    1,
    EXPECTED_IMAGE_COUNT,
    figsize=(20, 5)
)

for index, item in enumerate(processed_images):

    resized = item["resized"]

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    equalized_gray = cv2.equalizeHist(gray)

    faces = face_detector.detectMultiScale(
        equalized_gray,
        scaleFactor=HAAR_SCALE_FACTOR,
        minNeighbors=HAAR_MIN_NEIGHBORS,
        minSize=HAAR_MIN_SIZE
    )

    face_image = resized.copy()

    for (x, y, w, h) in faces:

        cv2.rectangle(
            face_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            face_image,
            "Face",
            (x, max(y - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    face_axes[index].imshow(
        cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
    )

    face_axes[index].set_title(
        f"Image {index+1}\nFaces Detected: {len(faces)}",
        fontsize=10
    )

    face_axes[index].axis("off")

    face_detection_results.append({
        "Image": item["name"],
        "Detected Faces": len(faces),
        "Detection Status": (
            "Face Detected" if len(faces) > 0
            else "No Face Detected"
        ),
        "Scale Factor": HAAR_SCALE_FACTOR,
        "Minimum Neighbors": HAAR_MIN_NEIGHBORS,
        "Minimum Face Size": str(HAAR_MIN_SIZE)
    })

    cv2.imwrite(
        str(FACES_DIR / f"face_detection_{index+1}.jpg"),
        face_image
    )

plt.suptitle(
    "HAAR CASCADE FACE DETECTION",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

face_detection_path = OUTPUT_DIR / "haar_face_detection.png"

plt.savefig(
    face_detection_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()

face_results_df = pd.DataFrame(
    face_detection_results
)

display(HTML("""
<h3 style="color:#334155;">Face Detection Results</h3>
<p>
A zero count means no face was detected by the classifier.
It does not necessarily mean that the image contains no face.
</p>
"""))

display(face_results_df)

face_results_df.to_csv(
    REPORTS_DIR / "face_detection_report.csv",
    index=False
)


# -------------------------- 13. PROCESSING TIME REPORT -----------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
13 | Image Processing Performance
</h2>
<p>
Processing time measures the duration of the main image transformation
pipeline for each image. It does not include plotting or file saving.
</p>
"""))

performance_df = pd.DataFrame([
    {
        "Image": item["name"],
        "Processing Time (Seconds)": round(
            item["processing_time"], 6
        )
    }
    for item in processed_images
])

display(performance_df)

processing_times = [
    item["processing_time"]
    for item in processed_images
]

average_time = float(np.mean(processing_times))
minimum_time = float(np.min(processing_times))
maximum_time = float(np.max(processing_times))
total_time = float(np.sum(processing_times))

images_per_second = (
    len(processed_images) / total_time
    if total_time > 0 else 0
)

performance_summary_df = pd.DataFrame({
    "Performance Metric": [
        "Average Processing Time (Seconds)",
        "Fastest Processing Time (Seconds)",
        "Slowest Processing Time (Seconds)",
        "Total Pipeline Processing Time (Seconds)",
        "Processing Throughput (Images/Second)"
    ],
    "Value": [
        round(average_time, 6),
        round(minimum_time, 6),
        round(maximum_time, 6),
        round(total_time, 6),
        round(images_per_second, 2)
    ]
})

display(HTML("""
<h3 style="color:#334155;">Performance Statistics</h3>
"""))

display(performance_summary_df)

performance_df.to_csv(
    REPORTS_DIR / "processing_performance.csv",
    index=False
)

performance_summary_df.to_csv(
    REPORTS_DIR / "performance_statistics.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    [f"Image {i+1}" for i in range(len(processing_times))],
    processing_times
)

ax.axhline(
    average_time,
    linestyle="--",
    label=f"Average: {average_time:.6f} sec"
)

ax.set_title(
    "IMAGE PROCESSING PERFORMANCE",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Input Image")
ax.set_ylabel("Processing Time (Seconds)")

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

performance_chart_path = OUTPUT_DIR / "processing_performance_chart.png"

plt.savefig(
    performance_chart_path,
    dpi=180,
    bbox_inches="tight"
)

plt.show()


# -------------------------- 14. SAVE PROCESSED IMAGES ------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
14 | Save Processed Images and Reports
</h2>
<p>
All intermediate image results are saved in organized folders
for easier inspection and reproducibility.
</p>
"""))

for index, item in enumerate(processed_images, start=1):

    # Resized images.
    cv2.imwrite(
        str(RESIZED_DIR / f"image_{index}_resized.jpg"),
        item["resized"]
    )

    # HSV images and channels.
    cv2.imwrite(
        str(HSV_DIR / f"image_{index}_hsv.png"),
        item["hsv"]
    )

    cv2.imwrite(
        str(HSV_DIR / f"image_{index}_hue.png"),
        item["hue"]
    )

    cv2.imwrite(
        str(HSV_DIR / f"image_{index}_saturation.png"),
        item["saturation"]
    )

    cv2.imwrite(
        str(HSV_DIR / f"image_{index}_value.png"),
        item["value"]
    )

    # Segmentation.
    cv2.imwrite(
        str(SEGMENTATION_DIR / f"image_{index}_color_mask.png"),
        item["mask"]
    )

    cv2.imwrite(
        str(SEGMENTATION_DIR / f"image_{index}_masked.jpg"),
        item["masked"]
    )

    cv2.imwrite(
        str(SEGMENTATION_DIR / f"image_{index}_segmented.jpg"),
        item["cleaned_segment"]
    )

    # Morphological processing.
    cv2.imwrite(
        str(MORPHOLOGY_DIR / f"image_{index}_opening.png"),
        item["morph_open"]
    )

    cv2.imwrite(
        str(MORPHOLOGY_DIR / f"image_{index}_closing.png"),
        item["morph_close"]
    )

    # Sobel edges.
    cv2.imwrite(
        str(EDGES_DIR / f"image_{index}_sobel_x.png"),
        item["sobel_x"]
    )

    cv2.imwrite(
        str(EDGES_DIR / f"image_{index}_sobel_y.png"),
        item["sobel_y"]
    )

    cv2.imwrite(
        str(EDGES_DIR / f"image_{index}_combined_edges.png"),
        item["combined_edges"]
    )


# -------------------------- 15. TECHNICAL INTERPRETATION ---------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
15 | Technical Interpretation
</h2>

<div style="
    background:#f8fafc;
    border:1px solid #cbd5e1;
    padding:22px;
    border-radius:12px;
    line-height:1.8;
">

<h3 style="color:#1e40af;">Image Processing Concepts</h3>

<b>1. Image Resizing:</b>
Changes image dimensions to 256 × 256 pixels for consistent processing.

<br><br>

<b>2. BGR Color Space:</b>
OpenCV reads color images in Blue, Green and Red channel order.

<br><br>

<b>3. HSV Color Space:</b>
Separates Hue, Saturation and Value, simplifying color segmentation.

<br><br>

<b>4. Hue:</b>
Represents the dominant color category.

<br><br>

<b>5. Saturation:</b>
Represents the intensity or purity of a color.

<br><br>

<b>6. Value:</b>
Represents the brightness of a color.

<br><br>

<b>7. Color Masking:</b>
Selects pixels within a configured HSV range.
White pixels represent selected regions; black pixels represent excluded regions.

<br><br>

<b>8. Masked Image:</b>
Uses the binary mask to retain selected color regions while suppressing others.

<br><br>

<b>9. Morphological Opening:</b>
Erosion followed by dilation helps remove small foreground noise.

<br><br>

<b>10. Morphological Closing:</b>
Dilation followed by erosion helps fill small holes and gaps.

<br><br>

<b>11. Sobel X:</b>
Computes the horizontal intensity derivative and tends to highlight vertical edges.

<br><br>

<b>12. Sobel Y:</b>
Computes the vertical intensity derivative and tends to highlight horizontal edges.

<br><br>

<b>13. Combined Sobel:</b>
Combines horizontal and vertical gradients to represent overall edge strength.

<br><br>

<b>14. Haar Cascade:</b>
Uses pretrained Haar-like features and cascade stages to detect frontal face patterns.

<br><br>

<b>15. Histogram Equalization:</b>
Improves grayscale contrast and may help face detection under some lighting conditions.

<br><br>

<b>16. Segmentation Coverage:</b>
Measures the percentage of pixels selected by the color mask.

<br><br>

<b>17. Processing Time:</b>
Measures the time required to execute the image transformation pipeline.

</div>
"""))


# -------------------------- 16. FINAL RESULTS DASHBOARD ----------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
16 | Final Results Dashboard
</h2>
"""))

total_faces = int(
    face_results_df["Detected Faces"].sum()
)

images_processed = len(processed_images)

total_selected_pixels = int(
    sum(item["selected_pixels"] for item in processed_images)
)

total_cleaned_pixels = int(
    sum(item["cleaned_pixels"] for item in processed_images)
)

total_pixels_all_images = (
    images_processed * IMAGE_SIZE[0] * IMAGE_SIZE[1]
)

overall_mask_coverage = (
    total_selected_pixels / total_pixels_all_images
) * 100

overall_cleaned_coverage = (
    total_cleaned_pixels / total_pixels_all_images
) * 100

summary_df = pd.DataFrame({
    "Metric": [
        "Images Processed",
        "Image Dimensions",
        "Color Conversion",
        "HSV Segmentation Color",
        "Lower HSV Threshold",
        "Upper HSV Threshold",
        "Segmentation Method",
        "Morphological Operations",
        "Edge Detection",
        "Face Detection Method",
        "Total Faces Detected",
        "Average Processing Time (Seconds)",
        "Fastest Processing Time (Seconds)",
        "Slowest Processing Time (Seconds)",
        "Total Pipeline Time (Seconds)",
        "Overall Mask Coverage (%)",
        "Overall Cleaned Mask Coverage (%)"
    ],
    "Result": [
        images_processed,
        "256 × 256",
        "BGR to HSV",
        "GREEN",
        LOWER_HSV.tolist(),
        UPPER_HSV.tolist(),
        "HSV InRange Mask",
        "Opening and Closing",
        "Sobel X, Sobel Y, Combined",
        "Haar Cascade",
        total_faces,
        round(average_time, 6),
        round(minimum_time, 6),
        round(maximum_time, 6),
        round(total_time, 6),
        round(overall_mask_coverage, 2),
        round(overall_cleaned_coverage, 2)
    ]
})

display(summary_df)

summary_df.to_csv(
    REPORTS_DIR / "task2_summary_report.csv",
    index=False
)


# -------------------------- 17. AUTOMATIC CONCLUSION -------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
17 | Final Technical Conclusion
</h2>
"""))

conclusion_text = f"""
The OpenCV image processing practical was executed successfully
using {images_processed} input images.

All images were resized to {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} pixels
and converted from BGR to HSV color space.

HSV-based GREEN color segmentation was performed using the configured
lower and upper thresholds. Morphological opening and closing were
applied to reduce small noise and fill small gaps.

Sobel X, Sobel Y and combined gradient magnitude were used to
extract image edges.

Haar Cascade frontal face detection identified a total of
{total_faces} face(s) across the five images.

The average image processing time was {average_time:.6f} seconds,
and the total measured pipeline time was {total_time:.6f} seconds.

The practical demonstrates image transformation, color segmentation,
morphological filtering, gradient-based edge detection,
face detection and performance measurement using OpenCV.
"""

display(HTML(f"""
<div style="
    background:linear-gradient(135deg,#eff6ff,#f0fdf4);
    border:1px solid #93c5fd;
    padding:22px;
    border-radius:12px;
    line-height:1.8;
">
    <h3 style="color:#1e40af;">Final Conclusion</h3>
    <p>{conclusion_text}</p>
</div>
"""))

with open(
    REPORTS_DIR / "task2_final_conclusion.txt",
    "w",
    encoding="utf-8"
) as conclusion_file:

    conclusion_file.write(conclusion_text)


# -------------------------- 18. OUTPUT VERIFICATION --------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
18 | Output Verification
</h2>
<p>
The output verification section checks that generated artifacts
exist and records their file sizes.
</p>
"""))

saved_files = [
    path for path in OUTPUT_DIR.rglob("*")
    if path.is_file()
]

saved_files_df = pd.DataFrame({
    "Saved File": [
        str(path.relative_to(OUTPUT_DIR))
        for path in saved_files
    ],
    "Size (KB)": [
        round(path.stat().st_size / 1024, 2)
        for path in saved_files
    ]
})

display(saved_files_df)

saved_files_df.to_csv(
    REPORTS_DIR / "saved_output_verification.csv",
    index=False
)

print("\nTask 2 Output Directory:")
print(OUTPUT_DIR.resolve())

print("\nNumber of files saved:", len(saved_files))

print("\nArtifact folders:")
print("Resized Images     :", RESIZED_DIR)
print("HSV Channels       :", HSV_DIR)
print("Segmentation       :", SEGMENTATION_DIR)
print("Morphology         :", MORPHOLOGY_DIR)
print("Sobel Edges        :", EDGES_DIR)
print("Face Detection     :", FACES_DIR)
print("Reports            :", REPORTS_DIR)

if len(saved_files) == 0:
    raise RuntimeError("No output files were saved.")

print("\nTASK 2 EXECUTION COMPLETED SUCCESSFULLY.")

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1d4ed8);
    color:white;
    padding:24px;
    border-radius:12px;
    text-align:center;
    margin-top:20px;
">
    <h2>TASK 2 — OPENCV IMAGE PROCESSING</h2>
    <p>
        Image loading, metadata inspection, resizing, HSV channel analysis,
        color segmentation, morphological processing, segmentation coverage,
        Sobel edge detection, Haar Cascade face detection,
        performance analysis, report generation and output verification
        have been completed.
    </p>
    <h3>EXECUTION COMPLETED SUCCESSFULLY</h3>
</div>
"""))

# ============================================================================
# END OF TASK 2
# ============================================================================




# ========================================================================
# NOTEBOOK CODE CELL 4
# ========================================================================


# =================================================================================================
# TASK 3 : CNN-BASED MNIST HANDWRITTEN DIGIT RECOGNITION
# M.Sc. IT | Deep Learning Practical Examination
# =================================================================================================
# Objective:
# 1. Load and explore the MNIST handwritten digit dataset.
# 2. Train an ANN baseline model.
# 3. Build and train a Convolutional Neural Network (CNN).
# 4. Compare ANN and CNN in terms of accuracy, parameters and training time.
# 5. Evaluate the CNN using a confusion matrix and classification report.
# 6. Visualize misclassified digits and CNN feature maps.
# =================================================================================================

from IPython.display import display, HTML

# -------------------------------------------------------------------------------------------------
# SECTION 3.1 : PRACTICAL TITLE AND OBJECTIVE
# -------------------------------------------------------------------------------------------------

display(HTML("""
<div style="background:linear-gradient(135deg,#172554,#1d4ed8);
            padding:25px;border-radius:14px;color:white;">
    <h1 style="margin:0;text-align:center;">TASK 3</h1>
    <h2 style="text-align:center;">CNN-Based MNIST Handwritten Digit Recognition</h2>
    <hr style="border:1px solid #93c5fd;">
    <p><b>Objective:</b> Develop and evaluate a CNN model for handwritten digit
    classification using the MNIST dataset and compare its performance with
    a traditional ANN model.</p>
    <p><b>Dataset:</b> MNIST | <b>Classes:</b> 0–9 |
    <b>Framework:</b> TensorFlow / Keras</p>
</div>
"""))

# -------------------------------------------------------------------------------------------------
# SECTION 3.2 : LOAD MNIST DATASET
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.2 Dataset Loading and Preparation</h2>"))

(x_train_full, y_train_full), (x_test_full, y_test_full) = tf.keras.datasets.mnist.load_data()

print("MNIST Dataset Loaded Successfully")
print("-" * 70)
print(f"Original Training Images : {x_train_full.shape}")
print(f"Original Training Labels : {y_train_full.shape}")
print(f"Original Testing Images  : {x_test_full.shape}")
print(f"Original Testing Labels  : {y_test_full.shape}")
print(f"Image Dimensions         : {x_train_full.shape[1:]} pixels")
print(f"Number of Classes        : {len(np.unique(y_train_full))}")

# Select 20,000 training and 4,000 testing samples
TRAIN_SAMPLES = 20000
TEST_SAMPLES = 4000

x_train = x_train_full[:TRAIN_SAMPLES].copy()
y_train = y_train_full[:TRAIN_SAMPLES].copy()

x_test = x_test_full[:TEST_SAMPLES].copy()
y_test = y_test_full[:TEST_SAMPLES].copy()

print("\nSelected Dataset")
print("-" * 70)
print(f"Training Samples : {len(x_train)}")
print(f"Testing Samples  : {len(x_test)}")

# -------------------------------------------------------------------------------------------------
# SECTION 3.3 : DATASET VISUALIZATION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.3 Sample Digit Visualization</h2>"))

fig, axes = plt.subplots(2, 5, figsize=(14, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(x_train[i], cmap="gray")
    ax.set_title(f"Label: {y_train[i]}", fontsize=12, fontweight="bold")
    ax.axis("off")

plt.suptitle("Sample MNIST Handwritten Digits", fontsize=17, fontweight="bold")
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.4 : CLASS DISTRIBUTION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.4 Class Distribution Analysis</h2>"))

class_counts = pd.Series(y_train).value_counts().sort_index()

class_distribution = pd.DataFrame({
    "Digit": class_counts.index,
    "Training Samples": class_counts.values
})

display(class_distribution)

plt.figure(figsize=(10, 5))
plt.bar(class_counts.index, class_counts.values)
plt.title("MNIST Training Dataset Class Distribution")
plt.xlabel("Digit Class")
plt.ylabel("Number of Samples")
plt.xticks(range(10))
plt.grid(axis="y", alpha=0.3)
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.5 : DATA PREPROCESSING
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.5 Data Preprocessing</h2>"))

# Normalize grayscale pixel values from 0–255 to 0–1
x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0

# ANN requires flattened 1D image vectors
x_train_ann = x_train_normalized.reshape(TRAIN_SAMPLES, 784)
x_test_ann = x_test_normalized.reshape(TEST_SAMPLES, 784)

# CNN requires a channel dimension: 28 x 28 x 1
x_train_cnn = x_train_normalized.reshape(TRAIN_SAMPLES, 28, 28, 1)
x_test_cnn = x_test_normalized.reshape(TEST_SAMPLES, 28, 28, 1)

print("Preprocessing Completed")
print("-" * 70)
print(f"ANN Training Shape : {x_train_ann.shape}")
print(f"ANN Testing Shape  : {x_test_ann.shape}")
print(f"CNN Training Shape : {x_train_cnn.shape}")
print(f"CNN Testing Shape  : {x_test_cnn.shape}")
print(f"Pixel Range        : {x_train_normalized.min():.1f} to {x_train_normalized.max():.1f}")

# -------------------------------------------------------------------------------------------------
# SECTION 3.6 : BUILD ANN BASELINE MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.6 Artificial Neural Network (ANN) Baseline</h2>"))

ann_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(784,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
], name="ANN_Baseline")

ann_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

ann_model.summary()

# -------------------------------------------------------------------------------------------------
# SECTION 3.7 : TRAIN ANN MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.7 ANN Model Training</h2>"))

ANN_EPOCHS = 8
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.10

ann_start_time = time.perf_counter()

ann_history = ann_model.fit(
    x_train_ann,
    y_train,
    epochs=ANN_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT,
    verbose=1
)

ann_training_time = time.perf_counter() - ann_start_time

ann_test_loss, ann_test_accuracy = ann_model.evaluate(
    x_test_ann, y_test, verbose=0
)

print(f"\nANN Test Accuracy : {ann_test_accuracy * 100:.2f}%")
print(f"ANN Test Loss     : {ann_test_loss:.4f}")
print(f"ANN Training Time : {ann_training_time:.2f} seconds")

# -------------------------------------------------------------------------------------------------
# SECTION 3.8 : ANN TRAINING PERFORMANCE
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.8 ANN Accuracy and Loss Curves</h2>"))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(ann_history.history["accuracy"], label="Training Accuracy")
axes[0].plot(ann_history.history["val_accuracy"], label="Validation Accuracy")
axes[0].set_title("ANN Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(ann_history.history["loss"], label="Training Loss")
axes[1].plot(ann_history.history["val_loss"], label="Validation Loss")
axes[1].set_title("ANN Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.9 : BUILD CNN MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.9 Convolutional Neural Network (CNN)</h2>"))

cnn_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, kernel_size=(3, 3),
        activation="relu",
        padding="same",
        name="conv1"
    ),
    tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2),
        name="pool1"
    ),

    tf.keras.layers.Conv2D(
        64, kernel_size=(3, 3),
        activation="relu",
        padding="same",
        name="conv2"
    ),
    tf.keras.layers.MaxPooling2D(
        pool_size=(2, 2),
        name="pool2"
    ),

    tf.keras.layers.Flatten(name="flatten"),
    tf.keras.layers.Dense(128, activation="relu", name="dense"),
    tf.keras.layers.Dropout(0.25, name="dropout"),
    tf.keras.layers.Dense(10, activation="softmax", name="output")
], name="CNN_MNIST_Classifier")

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

cnn_model.summary()

# -------------------------------------------------------------------------------------------------
# SECTION 3.10 : TRAIN CNN MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.10 CNN Model Training</h2>"))

CNN_EPOCHS = 8

cnn_start_time = time.perf_counter()

cnn_history = cnn_model.fit(
    x_train_cnn,
    y_train,
    epochs=CNN_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT,
    verbose=1
)

cnn_training_time = time.perf_counter() - cnn_start_time

cnn_test_loss, cnn_test_accuracy = cnn_model.evaluate(
    x_test_cnn, y_test, verbose=0
)

print(f"\nCNN Test Accuracy : {cnn_test_accuracy * 100:.2f}%")
print(f"CNN Test Loss     : {cnn_test_loss:.4f}")
print(f"CNN Training Time : {cnn_training_time:.2f} seconds")

# -------------------------------------------------------------------------------------------------
# SECTION 3.11 : CNN TRAINING PERFORMANCE
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.11 CNN Accuracy and Loss Curves</h2>"))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(cnn_history.history["accuracy"], label="Training Accuracy")
axes[0].plot(cnn_history.history["val_accuracy"], label="Validation Accuracy")
axes[0].set_title("CNN Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(cnn_history.history["loss"], label="Training Loss")
axes[1].plot(cnn_history.history["val_loss"], label="Validation Loss")
axes[1].set_title("CNN Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.12 : ANN VS CNN COMPARISON
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.12 ANN vs CNN Performance Comparison</h2>"))

comparison_df = pd.DataFrame({
    "Model": ["ANN", "CNN"],
    "Total Parameters": [
        ann_model.count_params(),
        cnn_model.count_params()
    ],
    "Test Accuracy (%)": [
        ann_test_accuracy * 100,
        cnn_test_accuracy * 100
    ],
    "Test Loss": [
        ann_test_loss,
        cnn_test_loss
    ],
    "Training Time (seconds)": [
        ann_training_time,
        cnn_training_time
    ]
})

display(comparison_df.round(4))

plt.figure(figsize=(9, 5))
plt.bar(
    comparison_df["Model"],
    comparison_df["Test Accuracy (%)"]
)
plt.title("ANN vs CNN Test Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.13 : CNN PREDICTIONS
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.13 CNN Prediction Analysis</h2>"))

cnn_probabilities = cnn_model.predict(x_test_cnn, verbose=0)
cnn_predictions = np.argmax(cnn_probabilities, axis=1)

print("First 20 Actual and Predicted Labels")
print("-" * 70)

prediction_df = pd.DataFrame({
    "Actual Digit": y_test[:20],
    "Predicted Digit": cnn_predictions[:20],
    "Confidence (%)": np.max(cnn_probabilities[:20], axis=1) * 100,
    "Correct Prediction": y_test[:20] == cnn_predictions[:20]
})

display(prediction_df.round(2))

# -------------------------------------------------------------------------------------------------
# SECTION 3.14 : CONFUSION MATRIX
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.14 CNN Confusion Matrix</h2>"))

confusion_matrix = tf.math.confusion_matrix(
    y_test,
    cnn_predictions,
    num_classes=10
).numpy()

plt.figure(figsize=(10, 8))
plt.imshow(confusion_matrix, cmap="Blues")
plt.title("CNN MNIST Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(range(10))
plt.yticks(range(10))
plt.colorbar()

for i in range(10):
    for j in range(10):
        plt.text(
            j, i, confusion_matrix[i, j],
            ha="center", va="center",
            color="white" if confusion_matrix[i, j] > confusion_matrix.max() * 0.5 else "black"
        )

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.15 : CLASSIFICATION REPORT
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.15 CNN Classification Report</h2>"))

classification_report = pd.DataFrame(
    tf.keras.metrics.sparse_categorical_accuracy(
        y_test, cnn_probabilities
    ).numpy()
)

# Use sklearn report if available in the master imports/environment
from sklearn.metrics import classification_report as sklearn_classification_report

print(
    sklearn_classification_report(
        y_test,
        cnn_predictions,
        labels=list(range(10)),
        target_names=[str(i) for i in range(10)],
        zero_division=0
    )
)

# -------------------------------------------------------------------------------------------------
# SECTION 3.16 : MISCLASSIFIED IMAGE ANALYSIS
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.16 Misclassified Digit Analysis</h2>"))

incorrect_indices = np.where(cnn_predictions != y_test)[0]

print(f"Total Incorrect Predictions : {len(incorrect_indices)}")
print(f"Total Test Samples          : {len(y_test)}")
print(f"Misclassification Rate      : {len(incorrect_indices) / len(y_test) * 100:.2f}%")

if len(incorrect_indices) > 0:

    selected_errors = incorrect_indices[:10]

    fig, axes = plt.subplots(2, 5, figsize=(15, 7))

    for ax, idx in zip(axes.flat, selected_errors):
        ax.imshow(x_test[idx], cmap="gray")
        ax.set_title(
            f"Actual: {y_test[idx]}\nPredicted: {cnn_predictions[idx]}",
            color="red"
        )
        ax.axis("off")

    plt.suptitle("CNN Misclassified Images (First 10)", fontsize=16)
    plt.tight_layout()
    plt.show()

else:
    print("No misclassified images found in the selected test subset.")

# -------------------------------------------------------------------------------------------------
# SECTION 3.17 : CNN FEATURE MAP VISUALIZATION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.17 CNN Feature Map Visualization</h2>"))

sample_image = x_test_cnn[0:1]

feature_model = tf.keras.Model(
    inputs=cnn_model.inputs,
    outputs=cnn_model.get_layer("conv1").output
)

feature_maps = feature_model.predict(sample_image, verbose=0)

fig, axes = plt.subplots(4, 4, figsize=(12, 10))

for i, ax in enumerate(axes.flat):
    ax.imshow(feature_maps[0, :, :, i], cmap="viridis")
    ax.set_title(f"Feature Map {i + 1}")
    ax.axis("off")

plt.suptitle("CNN First Convolutional Layer Feature Maps", fontsize=16)
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 3.18 : FINAL PERFORMANCE SUMMARY
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#1d4ed8;'>3.18 Final Technical Summary</h2>"))

accuracy_difference = (cnn_test_accuracy - ann_test_accuracy) * 100

summary_df = pd.DataFrame({
    "Metric": [
        "Training Samples",
        "Testing Samples",
        "Image Size",
        "ANN Test Accuracy",
        "CNN Test Accuracy",
        "CNN Accuracy Improvement",
        "ANN Training Time",
        "CNN Training Time",
        "ANN Parameters",
        "CNN Parameters",
        "CNN Misclassified Images"
    ],
    "Result": [
        TRAIN_SAMPLES,
        TEST_SAMPLES,
        "28 × 28 grayscale",
        f"{ann_test_accuracy * 100:.2f}%",
        f"{cnn_test_accuracy * 100:.2f}%",
        f"{accuracy_difference:+.2f} percentage points",
        f"{ann_training_time:.2f} seconds",
        f"{cnn_training_time:.2f} seconds",
        ann_model.count_params(),
        cnn_model.count_params(),
        len(incorrect_indices)
    ]
})

display(summary_df)

display(HTML(f"""
<div style="background:#f0fdf4;border-left:6px solid #16a34a;
            padding:20px;border-radius:8px;">
    <h3 style="color:#166534;">Practical Conclusion</h3>
    <p>The ANN and CNN models were trained and evaluated on the MNIST
    handwritten digit dataset.</p>
    <p><b>ANN Test Accuracy:</b> {ann_test_accuracy * 100:.2f}%</p>
    <p><b>CNN Test Accuracy:</b> {cnn_test_accuracy * 100:.2f}%</p>
    <p><b>Accuracy Difference:</b> {accuracy_difference:+.2f} percentage points</p>
    <p>The ANN processes flattened pixel vectors, while the CNN uses convolution
    and pooling operations to learn spatial patterns and visual features.
    This makes CNNs well suited for image classification tasks.</p>
</div>
"""))

# -------------------------------------------------------------------------------------------------
# END OF TASK 3
# -------------------------------------------------------------------------------------------------

print("=" * 90)
print("TASK 3 COMPLETED SUCCESSFULLY")
print("MNIST ANN vs CNN Handwritten Digit Recognition")
print("=" * 90)




# ========================================================================
# NOTEBOOK CODE CELL 5
# ========================================================================


# =================================================================================================
# TASK 4 : GRU-BASED TIME-SERIES TEMPERATURE FORECASTING
# M.Sc. IT | Deep Learning Practical Examination
# =================================================================================================
# OBJECTIVES:
# 1. Load and explore Daily Minimum Temperatures dataset.
# 2. Perform data cleaning and missing-value handling.
# 3. Visualize long-term temperature trends and yearly seasonality.
# 4. Perform chronological 80:20 train-test split.
# 5. Apply MinMaxScaler using training data only.
# 6. Create 30-day sliding window sequences.
# 7. Build and train a GRU-based regression model.
# 8. Evaluate predictions using RMSE and MAE.
# 9. Compare GRU performance with a naive persistence baseline.
# 10. Visualize predictions and save the trained model.
# =================================================================================================

display(HTML("""
<div style="background:linear-gradient(135deg,#0f172a,#0369a1);
            padding:25px;border-radius:14px;color:white;">
    <h1 style="text-align:center;margin:0;">TASK 4</h1>
    <h2 style="text-align:center;">GRU-Based Time-Series Temperature Forecasting</h2>
    <hr style="border:1px solid #7dd3fc;">
    <p><b>Objective:</b> Predict future daily minimum temperatures using a
    Gated Recurrent Unit (GRU) neural network and compare its performance
    with a naive persistence forecasting baseline.</p>
    <p><b>Dataset:</b> Daily Minimum Temperatures |
    <b>Target:</b> Temperature in Celsius |
    <b>Framework:</b> TensorFlow / Keras</p>
</div>
"""))

# -------------------------------------------------------------------------------------------------
# SECTION 4.1 : DATASET LOADING
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.1 Dataset Loading and Inspection</h2>"))

DATASET_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)

DATASET_PATH = Path("daily-min-temperatures.csv")

if DATASET_PATH.exists():
    temperature_df = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded from local file: {DATASET_PATH.resolve()}")
else:
    temperature_df = pd.read_csv(DATASET_URL)
    temperature_df.to_csv(DATASET_PATH, index=False)
    print("Dataset downloaded successfully.")
    print(f"Local copy saved at: {DATASET_PATH.resolve()}")

temperature_df.columns = temperature_df.columns.str.strip()

if not {"Date", "Temp"}.issubset(temperature_df.columns):
    raise ValueError(
        "Dataset must contain the required columns: Date and Temp."
    )

temperature_df["Date"] = pd.to_datetime(
    temperature_df["Date"],
    errors="coerce"
)

temperature_df["Temp"] = pd.to_numeric(
    temperature_df["Temp"],
    errors="coerce"
)

print("\nDataset Overview")
print("-" * 75)
print(f"Dataset Shape       : {temperature_df.shape}")
print(f"Column Names        : {temperature_df.columns.tolist()}")
print(f"Date Range          : {temperature_df['Date'].min()} to {temperature_df['Date'].max()}")
print(f"Missing Date Values : {temperature_df['Date'].isna().sum()}")
print(f"Missing Temp Values : {temperature_df['Temp'].isna().sum()}")

display(temperature_df.head(10))

# -------------------------------------------------------------------------------------------------
# SECTION 4.2 : DATA CLEANING AND MISSING VALUE HANDLING
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.2 Data Cleaning and Missing Value Handling</h2>"))

initial_rows = len(temperature_df)

temperature_df = temperature_df.dropna(subset=["Date"])

temperature_df = temperature_df.sort_values("Date")

temperature_df = temperature_df.drop_duplicates(
    subset=["Date"],
    keep="last"
)

temperature_df = temperature_df.set_index("Date")

# Ensure a continuous daily date index
temperature_df = temperature_df.asfreq("D")

missing_before = temperature_df["Temp"].isna().sum()

# Interpolate missing temperatures using time-based interpolation
temperature_df["Temp"] = temperature_df["Temp"].interpolate(
    method="time",
    limit_direction="both"
)

missing_after = temperature_df["Temp"].isna().sum()

temperature_df = temperature_df.dropna(subset=["Temp"])

print("Data Cleaning Report")
print("-" * 75)
print(f"Initial Records           : {initial_rows}")
print(f"Records After Cleaning    : {len(temperature_df)}")
print(f"Missing Values Before     : {missing_before}")
print(f"Missing Values After      : {missing_after}")
print(f"Interpolated Values       : {missing_before - missing_after}")
print(f"Final Dataset Shape       : {temperature_df.shape}")

display(temperature_df.describe().round(3))

# -------------------------------------------------------------------------------------------------
# SECTION 4.3 : FULL TIME-SERIES VISUALIZATION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.3 Full Temperature Time-Series Visualization</h2>"))

plt.figure(figsize=(16, 6))

plt.plot(
    temperature_df.index,
    temperature_df["Temp"],
    linewidth=0.8,
    label="Daily Minimum Temperature"
)

plt.title(
    "Daily Minimum Temperatures (1981–1990)",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 4.4 : ONE-YEAR SEASONALITY ANALYSIS
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.4 One-Year Temperature and Seasonality Analysis</h2>"))

year_data = temperature_df.loc["1981"]

plt.figure(figsize=(15, 5))

plt.plot(
    year_data.index,
    year_data["Temp"],
    label="Daily Temperature",
    linewidth=1.2
)

plt.title("Daily Minimum Temperature During 1981")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

monthly_average = temperature_df["Temp"].resample("ME").mean()

plt.figure(figsize=(14, 5))

plt.plot(
    monthly_average.index,
    monthly_average.values,
    marker="o",
    linewidth=1.5
)

plt.title("Monthly Average Temperature Trend")
plt.xlabel("Date")
plt.ylabel("Average Temperature (°C)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 4.5 : CHRONOLOGICAL TRAIN-TEST SPLIT
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.5 Chronological 80:20 Train-Test Split</h2>"))

temperature_values = temperature_df["Temp"].values.astype("float32")
temperature_dates = temperature_df.index

split_index = int(len(temperature_values) * 0.80)

train_values = temperature_values[:split_index]
test_values = temperature_values[split_index:]

train_dates = temperature_dates[:split_index]
test_dates = temperature_dates[split_index:]

print("Chronological Data Split")
print("-" * 75)
print(f"Total Records   : {len(temperature_values)}")
print(f"Training Records: {len(train_values)} ({len(train_values)/len(temperature_values)*100:.1f}%)")
print(f"Testing Records : {len(test_values)} ({len(test_values)/len(temperature_values)*100:.1f}%)")
print(f"Training Period : {train_dates.min()} to {train_dates.max()}")
print(f"Testing Period  : {test_dates.min()} to {test_dates.max()}")

plt.figure(figsize=(15, 5))

plt.plot(train_dates, train_values, label="Training Data")
plt.plot(test_dates, test_values, label="Testing Data")

plt.axvline(
    test_dates[0],
    color="red",
    linestyle="--",
    label="Train-Test Boundary"
)

plt.title("Chronological Train-Test Split")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 4.6 : MINMAX SCALING
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.6 MinMax Scaling</h2>"))

temperature_scaler = MinMaxScaler(feature_range=(0, 1))

# Fit scaler ONLY on training data to prevent data leakage
temperature_scaler.fit(train_values.reshape(-1, 1))

# Transform entire series using training-fitted scaler
scaled_temperature = temperature_scaler.transform(
    temperature_values.reshape(-1, 1)
).flatten()

scaled_train = scaled_temperature[:split_index]
scaled_test = scaled_temperature[split_index:]

print("Scaling Completed")
print("-" * 75)
print(f"Training Scaled Min : {scaled_train.min():.4f}")
print(f"Training Scaled Max : {scaled_train.max():.4f}")
print(f"Testing Scaled Min  : {scaled_test.min():.4f}")
print(f"Testing Scaled Max  : {scaled_test.max():.4f}")
print("Scaler fitted exclusively on training observations.")

# -------------------------------------------------------------------------------------------------
# SECTION 4.7 : 30-DAY SEQUENCE GENERATION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.7 Sliding Window Sequence Generation</h2>"))

LOOKBACK = 30

def create_sequences(data, lookback):
    X, y = [], []

    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i])

    return np.array(X), np.array(y)

# Training sequences are created only from training data
X_train, y_train_seq = create_sequences(
    scaled_train,
    LOOKBACK
)

# Testing sequences use previous observations as context,
# including the last 30 training days for the first test prediction.
test_context = scaled_temperature[
    split_index - LOOKBACK:
]

X_test, y_test_seq = create_sequences(
    test_context,
    LOOKBACK
)

# Add feature dimension required by GRU
X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

y_test_actual = test_values

print("Sequence Generation Completed")
print("-" * 75)
print(f"Lookback Window : {LOOKBACK} days")
print(f"X_train Shape   : {X_train.shape}")
print(f"y_train Shape   : {y_train_seq.shape}")
print(f"X_test Shape    : {X_test.shape}")
print(f"y_test Shape    : {y_test_seq.shape}")
print("Forecast Target : Next day's minimum temperature")

# -------------------------------------------------------------------------------------------------
# SECTION 4.8 : BUILD GRU MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.8 GRU Neural Network Architecture</h2>"))

gru_model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(LOOKBACK, 1),
        name="Temperature_Sequence_Input"
    ),

    tf.keras.layers.GRU(
        32,
        activation="tanh",
        name="GRU_Layer"
    ),

    tf.keras.layers.Dense(
        1,
        name="Temperature_Output"
    )
], name="GRU_Temperature_Forecaster")

gru_model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

gru_model.summary()

# -------------------------------------------------------------------------------------------------
# SECTION 4.9 : TRAIN GRU MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.9 GRU Model Training</h2>"))

GRU_EPOCHS = 15
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.10

gru_start_time = time.perf_counter()

gru_history = gru_model.fit(
    X_train,
    y_train_seq,
    epochs=GRU_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT,
    shuffle=False,
    verbose=1
)

gru_training_time = time.perf_counter() - gru_start_time

print(f"\nGRU Training Time: {gru_training_time:.2f} seconds")

# -------------------------------------------------------------------------------------------------
# SECTION 4.10 : TRAINING AND VALIDATION CURVES
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.10 GRU Training and Validation Curves</h2>"))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(
    gru_history.history["loss"],
    label="Training Loss"
)

axes[0].plot(
    gru_history.history["val_loss"],
    label="Validation Loss"
)

axes[0].set_title("GRU Training and Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    gru_history.history["mae"],
    label="Training MAE"
)

axes[1].plot(
    gru_history.history["val_mae"],
    label="Validation MAE"
)

axes[1].set_title("GRU Training and Validation MAE")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MAE")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 4.11 : GRU PREDICTION AND INVERSE TRANSFORMATION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.11 Temperature Prediction and Inverse Scaling</h2>"))

scaled_predictions = gru_model.predict(
    X_test,
    verbose=0
)

# Convert normalized predictions back to Celsius
gru_predictions = temperature_scaler.inverse_transform(
    scaled_predictions
).flatten()

actual_test_temperatures = y_test_actual

print("Prediction Completed")
print("-" * 75)
print(f"Actual Test Samples      : {len(actual_test_temperatures)}")
print(f"GRU Prediction Samples   : {len(gru_predictions)}")
print(f"Actual Temperature Range : {actual_test_temperatures.min():.2f} to {actual_test_temperatures.max():.2f} °C")
print(f"Predicted Range          : {gru_predictions.min():.2f} to {gru_predictions.max():.2f} °C")

# -------------------------------------------------------------------------------------------------
# SECTION 4.12 : ACTUAL VS PREDICTED TEMPERATURE
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.12 Actual vs Predicted Temperature — First 200 Test Days</h2>"))

PLOT_DAYS = min(200, len(actual_test_temperatures))

plt.figure(figsize=(16, 6))

plt.plot(
    test_dates[:PLOT_DAYS],
    actual_test_temperatures[:PLOT_DAYS],
    label="Actual Temperature",
    linewidth=1.5
)

plt.plot(
    test_dates[:PLOT_DAYS],
    gru_predictions[:PLOT_DAYS],
    label="GRU Predicted Temperature",
    linewidth=1.5
)

plt.title("GRU Temperature Forecast: Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 4.13 : RMSE AND MAE EVALUATION
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.13 GRU Evaluation — RMSE and MAE</h2>"))

gru_rmse = np.sqrt(
    mean_squared_error(
        actual_test_temperatures,
        gru_predictions
    )
)

gru_mae = mean_absolute_error(
    actual_test_temperatures,
    gru_predictions
)

print("GRU Evaluation Metrics")
print("-" * 75)
print(f"RMSE : {gru_rmse:.4f} °C")
print(f"MAE  : {gru_mae:.4f} °C")

display(HTML("""
<div style="background:#eff6ff;padding:18px;border-radius:10px;">
    <h3 style="color:#1d4ed8;">Evaluation Formulas</h3>
    <p><b>RMSE</b> = √[ Σ(Actual − Predicted)² / N ]</p>
    <p><b>MAE</b> = Σ|Actual − Predicted| / N</p>
    <p>RMSE penalizes larger prediction errors more strongly, while MAE
    represents the average absolute prediction error in Celsius.</p>
</div>
"""))

# -------------------------------------------------------------------------------------------------
# SECTION 4.14 : NAIVE PERSISTENCE BASELINE
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.14 Naive Persistence Baseline Comparison</h2>"))

# Naive forecast: tomorrow's temperature equals today's temperature.
# For the first test prediction, today's value is the final training observation.
naive_predictions = temperature_values[split_index - 1:-1]

naive_rmse = np.sqrt(
    mean_squared_error(
        actual_test_temperatures,
        naive_predictions
    )
)

naive_mae = mean_absolute_error(
    actual_test_temperatures,
    naive_predictions
)

comparison_df = pd.DataFrame({
    "Model": [
        "Naive Persistence Baseline",
        "GRU Neural Network"
    ],
    "RMSE (°C)": [
        naive_rmse,
        gru_rmse
    ],
    "MAE (°C)": [
        naive_mae,
        gru_mae
    ]
})

display(comparison_df.round(4))

plt.figure(figsize=(10, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["RMSE (°C)"]
)

plt.title("RMSE Comparison: Naive Baseline vs GRU")
plt.ylabel("RMSE (°C)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------------------
# SECTION 4.15 : BASELINE IMPROVEMENT ANALYSIS
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.15 Baseline Improvement Analysis</h2>"))

if naive_rmse > 0:
    rmse_improvement = (
        (naive_rmse - gru_rmse) / naive_rmse
    ) * 100
else:
    rmse_improvement = 0

if naive_mae > 0:
    mae_improvement = (
        (naive_mae - gru_mae) / naive_mae
    ) * 100
else:
    mae_improvement = 0

print(f"Naive Baseline RMSE : {naive_rmse:.4f} °C")
print(f"GRU RMSE            : {gru_rmse:.4f} °C")
print(f"RMSE Improvement    : {rmse_improvement:.2f}%")
print()
print(f"Naive Baseline MAE  : {naive_mae:.4f} °C")
print(f"GRU MAE             : {gru_mae:.4f} °C")
print(f"MAE Improvement     : {mae_improvement:.2f}%")

# -------------------------------------------------------------------------------------------------
# SECTION 4.16 : SAVE TRAINED GRU MODEL
# -------------------------------------------------------------------------------------------------

display(HTML("<h2 style='color:#0369a1;'>4.16 Saving the Trained GRU Model</h2>"))

MODEL_PATH = Path("rnn_temperature_model.h5")

gru_model.save(MODEL_PATH)

print("Model Saved Successfully")
print("-" * 75)
print(f"Saved Model Path : {MODEL_PATH.resolve()}")
print(f"File Exists      : {MODEL_PATH.exists()}")
print(f"File Size        : {MODEL_PATH.stat().st_size / 1024:.2f} KB")

# -------------------------------------------------------------------------------------------------
# SECTION 4.17 : TECHNICAL INTERPRETATION
# -------------------------------------------------------------------------------------------------

display(HTML(f"""
<div style="background:#f0fdf4;border-left:6px solid #16a34a;
            padding:22px;border-radius:10px;">
    <h2 style="color:#166534;">4.17 Technical Interpretation and Conclusion</h2>

    <p><b>Dataset:</b> Daily Minimum Temperatures</p>
    <p><b>Training Records:</b> {len(train_values)}</p>
    <p><b>Testing Records:</b> {len(test_values)}</p>
    <p><b>Sequence Length:</b> {LOOKBACK} days</p>
    <p><b>GRU RMSE:</b> {gru_rmse:.4f} °C</p>
    <p><b>GRU MAE:</b> {gru_mae:.4f} °C</p>
    <p><b>Naive Baseline RMSE:</b> {naive_rmse:.4f} °C</p>
    <p><b>Naive Baseline MAE:</b> {naive_mae:.4f} °C</p>

    <hr>

    <h3 style="color:#166534;">Why GRU is Suitable</h3>
    <ul>
        <li>GRU is a recurrent neural network designed for sequential data.</li>
        <li>Update and reset gates help retain useful historical information.</li>
        <li>It can learn temporal dependencies and recurring temperature patterns.</li>
        <li>It is generally computationally simpler than an LSTM.</li>
    </ul>

    <h3 style="color:#166534;">Seasonality</h3>
    <p>Temperature values fluctuate over time and can show recurring
    seasonal patterns. Historical windows help the model learn trends
    and local temporal dependencies.</p>

    <h3 style="color:#166534;">Limitations</h3>
    <ul>
        <li>Sudden weather changes may not be captured accurately.</li>
        <li>Predictions depend on the quality and length of historical input.</li>
        <li>Long-term forecasts can accumulate errors.</li>
        <li>A simple GRU may not fully represent complex seasonal behavior.</li>
    </ul>

    <h3 style="color:#166534;">Final Conclusion</h3>
    <p>The GRU model was trained to predict the next day's minimum temperature
    from the preceding {LOOKBACK} days. Its performance was evaluated using
    RMSE and MAE and compared with a naive persistence baseline.</p>
    <p>The GRU model is considered better than the baseline only if its
    measured evaluation errors are lower. The results above provide the
    experimental evidence for that conclusion.</p>
</div>
"""))

# -------------------------------------------------------------------------------------------------
# END OF TASK 4
# -------------------------------------------------------------------------------------------------

print("=" * 90)
print("TASK 4 COMPLETED SUCCESSFULLY")
print("GRU-Based Daily Minimum Temperature Forecasting")
print("=" * 90)




# ========================================================================
# NOTEBOOK CODE CELL 6
# ========================================================================


# =============================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 5: TRANSFORMER NLP APPLICATIONS
# Fill-Mask | Question Answering | Text Generation
# MCA
# =============================================================================

# MASTER IMPORTS CELL MUST BE EXECUTED BEFORE THIS CELL.
#
# Required existing imports:
# os, sys, time, random, np, pd, plt, sns, display, HTML,
# torch, transformers, pipeline
#
# =============================================================================


# =============================================================================
# 5.1 PROFESSIONAL NOTEBOOK CONFIGURATION
# =============================================================================

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = 0 if torch.cuda.is_available() else -1

OUTPUT_DIR = os.path.abspath("task5_transformer_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

display(HTML("""
<div style="
    background:linear-gradient(135deg,#172554,#1d4ed8);
    padding:28px;
    border-radius:15px;
    color:white;
    box-shadow:0 5px 15px rgba(0,0,0,0.15);
">
    <h1 style="text-align:center;margin:0;">
        TASK 5: TRANSFORMER NLP APPLICATIONS
    </h1>
    <h3 style="text-align:center;font-weight:normal;">
        Fill-Mask • Question Answering • Text Generation
    </h3>
    <p style="text-align:center;">
        Deep Learning Practical 6 | MCA
    </p>
</div>
"""))

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.1 Introduction and Objectives
</h2>

<p>
<b>Transformers</b> are deep learning architectures based on self-attention
mechanisms. They learn contextual relationships between tokens and are
widely used in Natural Language Processing (NLP).
</p>

<h3>Objectives</h3>
<ul>
    <li>Perform contextual word prediction using Fill-Mask.</li>
    <li>Answer questions using a supplied text context.</li>
    <li>Generate text using an autoregressive language model.</li>
    <li>Compare predictions, confidence, and generation behavior.</li>
    <li>Evaluate model outputs and identify limitations.</li>
    <li>Generate visualizations and structured result reports.</li>
</ul>
"""))

print("Random Seed:", RANDOM_SEED)
print("Execution Device:", "GPU" if DEVICE == 0 else "CPU")
print("Output Directory:", OUTPUT_DIR)


# =============================================================================
# 5.2 ENVIRONMENT AND PRETRAINED MODEL LOADING
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.2 Environment and Pretrained Model Loading
</h2>
"""))

print("=" * 75)
print("TRANSFORMER NLP ENVIRONMENT")
print("=" * 75)

print("Python Version:", sys.version.split()[0])
print("PyTorch Version:", torch.__version__)
print("Transformers Version:", transformers.__version__)
print("Execution Device:", "GPU" if DEVICE == 0 else "CPU")

print("\nLoading pretrained Transformer models...")
print("First-time downloads may require internet access.\n")

model_loading_start = time.time()

# ---------------------------------------------------------------------
# MODEL 1: FILL-MASK
# ---------------------------------------------------------------------

try:
    fill_masker = pipeline(
        task="fill-mask",
        model="distilbert/distilbert-base-uncased",
        device=DEVICE
    )

    print("Fill-Mask model loaded successfully.")

except Exception as error:
    raise RuntimeError(
        "Fill-Mask model loading failed. Check internet and Transformers setup."
    ) from error


# ---------------------------------------------------------------------
# MODEL 2: CONTEXT-BASED QUESTION ANSWERING
# ---------------------------------------------------------------------
# Instruction-tuned generative QA.
# This is generative QA, not extractive span QA.

try:
    qa_model = pipeline(
        task="text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        device=DEVICE
    )

    print("Context-based QA model loaded successfully.")

except Exception as error:
    raise RuntimeError(
        "QA model loading failed. Check internet and available memory."
    ) from error


# ---------------------------------------------------------------------
# MODEL 3: AUTOREGRESSIVE TEXT GENERATION
# ---------------------------------------------------------------------

try:
    text_generator = pipeline(
        task="text-generation",
        model="distilbert/distilgpt2",
        device=DEVICE
    )

    print("Text Generation model loaded successfully.")

except Exception as error:
    raise RuntimeError(
        "Text Generation model loading failed. Check internet and setup."
    ) from error


model_loading_time = time.time() - model_loading_start

print("\n" + "=" * 75)
print("ALL TRANSFORMER MODELS LOADED SUCCESSFULLY")
print("=" * 75)

print(f"Total Model Loading Time: {model_loading_time:.2f} seconds")

model_info_df = pd.DataFrame({
    "Application": [
        "Fill-Mask",
        "Question Answering",
        "Text Generation"
    ],
    "Model": [
        "DistilBERT Base Uncased",
        "Qwen2.5-0.5B-Instruct",
        "DistilGPT-2"
    ],
    "Pipeline": [
        "fill-mask",
        "text-generation",
        "text-generation"
    ],
    "Purpose": [
        "Predict missing tokens",
        "Generate answers from supplied context",
        "Generate autoregressive continuations"
    ],
    "Architecture": [
        "Encoder",
        "Decoder",
        "Decoder"
    ]
})

display(HTML("<h3 style='color:#2563eb;'>Loaded Transformer Models</h3>"))
display(model_info_df)

model_info_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_loading_summary.csv"),
    index=False
)


# =============================================================================
# 5.3 NLP DATASET PREPARATION
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.3 NLP Dataset Preparation
</h2>

<p>
A small educational dataset is prepared to demonstrate contextual NLP
tasks using pretrained Transformer models.
</p>
"""))

paragraphs = [
    """
    India is a country in South Asia. New Delhi is its capital.
    India is known for its cultural diversity, historical monuments,
    and technological development.
    """,

    """
    The Indian Space Research Organisation, known as ISRO,
    is responsible for India's space research and exploration.
    Chandrayaan missions study the Moon, while Mangalyaan
    explored Mars.
    """,

    """
    Artificial Intelligence is an important field of computer science.
    Machine learning systems learn patterns from data, while
    deep learning uses neural networks with multiple layers.
    """,

    """
    Transformers use attention mechanisms to understand relationships
    between words. Models such as BERT are useful for understanding
    language, while GPT-style models are designed for text generation.
    """,

    """
    Python is a popular programming language used in data science,
    machine learning, automation, and web development.
    Libraries such as NumPy, Pandas, TensorFlow, and PyTorch
    support scientific computing and artificial intelligence.
    """
]

paragraph_topics = [
    "India",
    "ISRO and Space",
    "Artificial Intelligence",
    "Transformers",
    "Python and Data Science"
]

paragraph_df = pd.DataFrame({
    "Paragraph ID": range(1, len(paragraphs) + 1),
    "Topic": paragraph_topics,
    "Text": [p.strip() for p in paragraphs]
})

display(HTML("<h3 style='color:#2563eb;'>NLP Text Dataset</h3>"))
display(paragraph_df)

total_words = sum(len(p.split()) for p in paragraphs)

print("Total Paragraphs:", len(paragraphs))
print("Total Words:", total_words)

paragraph_df.to_csv(
    os.path.join(OUTPUT_DIR, "nlp_dataset.csv"),
    index=False
)


# =============================================================================
# 5.4 FILL-MASK: CONTEXTUAL TOKEN PREDICTION
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.4 Fill-Mask: Contextual Token Prediction
</h2>

<p>
Fill-Mask predicts a missing token by considering its surrounding context.
DistilBERT was pretrained using a masked language modeling objective.
</p>
"""))

# Each expected answer is a SINGLE token.
# This avoids unfair comparison with multi-token answers such as "New Delhi".

masked_sentences = [
    "India is a country in [MASK].",
    "New Delhi is the capital of [MASK].",
    "ISRO is India's space [MASK].",
    "Artificial Intelligence is a field of [MASK].",
    "Python is a popular programming [MASK]."
]

fill_mask_reference = {
    "India is a country in [MASK].": "asia",
    "New Delhi is the capital of [MASK].": "india",
    "ISRO is India's space [MASK].": "agency",
    "Artificial Intelligence is a field of [MASK].": "research",
    "Python is a popular programming [MASK].": "language"
}

fill_mask_results = []

for sentence in masked_sentences:

    print("\n" + "=" * 75)
    print("INPUT SENTENCE:", sentence)
    print("=" * 75)

    predictions = fill_masker(
        sentence,
        top_k=5
    )

    expected_token = fill_mask_reference[sentence]

    for rank, prediction in enumerate(predictions, start=1):

        predicted_token = prediction["token_str"].strip()
        confidence = float(prediction["score"])

        is_reference_match = (
            predicted_token.lower() == expected_token.lower()
        )

        result = {
            "Input Sentence": sentence,
            "Rank": rank,
            "Predicted Token": predicted_token,
            "Confidence": confidence,
            "Completed Sentence": prediction["sequence"],
            "Reference Token": expected_token,
            "Reference Match": is_reference_match
        }

        fill_mask_results.append(result)

        print(
            f"Rank {rank}: {predicted_token:<18}"
            f"Confidence: {confidence:.4f}"
            f" | Reference Match: {is_reference_match}"
        )

fill_mask_df = pd.DataFrame(fill_mask_results)

display(HTML("<h3 style='color:#2563eb;'>Fill-Mask Prediction Results</h3>"))
display(fill_mask_df.round(4))

fill_mask_df.to_csv(
    os.path.join(OUTPUT_DIR, "fill_mask_predictions.csv"),
    index=False
)


# ---------------------------------------------------------------------
# FILL-MASK CONFIDENCE VISUALIZATION
# ---------------------------------------------------------------------

plt.figure(figsize=(14, 7))

sns.barplot(
    data=fill_mask_df,
    x="Input Sentence",
    y="Confidence",
    hue="Rank"
)

plt.title(
    "DistilBERT Fill-Mask Prediction Confidence",
    fontsize=16
)

plt.xlabel("Masked Input Sentence")
plt.ylabel("Prediction Probability")

plt.xticks(rotation=30, ha="right")
plt.ylim(0, 1)

plt.legend(title="Prediction Rank")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "fill_mask_confidence.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------------
# FILL-MASK EVALUATION
# ---------------------------------------------------------------------

fill_mask_top1 = fill_mask_df[fill_mask_df["Rank"] == 1]

fill_mask_top1_matches = int(
    fill_mask_top1["Reference Match"].sum()
)

fill_mask_top1_accuracy = (
    fill_mask_top1_matches / len(fill_mask_top1) * 100
    if len(fill_mask_top1) > 0 else 0
)

fill_mask_top5_matches = (
    fill_mask_df.groupby("Input Sentence")["Reference Match"]
    .max()
    .sum()
)

fill_mask_top5_accuracy = (
    fill_mask_top5_matches / len(masked_sentences) * 100
)

fill_mask_summary_df = pd.DataFrame({
    "Metric": [
        "Total Test Sentences",
        "Top-1 Reference Matches",
        "Top-1 Reference Match Percentage",
        "Top-5 Reference Matches",
        "Top-5 Reference Match Percentage"
    ],
    "Value": [
        len(fill_mask_top1),
        fill_mask_top1_matches,
        round(fill_mask_top1_accuracy, 2),
        int(fill_mask_top5_matches),
        round(fill_mask_top5_accuracy, 2)
    ]
})

display(HTML("<h3 style='color:#2563eb;'>Fill-Mask Evaluation Summary</h3>"))
display(fill_mask_summary_df)

fill_mask_summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "fill_mask_evaluation_summary.csv"),
    index=False
)

display(HTML("""
<h3 style="color:#047857;">Technical Interpretation</h3>

<ul>
    <li>Fill-Mask predicts possible tokens using contextual representations.</li>
    <li>The top-ranked token has the highest probability among returned candidates.</li>
    <li>Confidence is a model probability, not a guarantee of factual correctness.</li>
    <li>Reference matching evaluates these sample sentences only.</li>
    <li>Top-5 matching measures whether the reference appears anywhere in the
    five returned candidates.</li>
    <li>These sample metrics are not a general language-model benchmark.</li>
</ul>
"""))


# ---------------------------------------------------------------------
# SECTION 5.5: QUESTION ANSWERING EVALUATION
# Expected Answer Matching | Context Grounding | Hallucination Audit
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:#eff6ff;
    padding:20px;
    border-radius:12px;
    border-left:6px solid #2563eb;
">

<h2 style="color:#1d4ed8;margin-top:0;">
5.5 Question Answering Evaluation
</h2>

<p style="font-size:15px;color:#334155;">
This experiment evaluates context-based Question Answering using
expected-answer matching, context grounding, unanswerable question
detection, possible hallucination identification, and answer quality
analysis.
</p>

<p style="color:#64748b;">
Model: Qwen2.5-0.5B-Instruct
</p>

</div>
"""))


# ---------------------------------------------------------------------
# 1. PREPARE QA EVALUATION DATASET
# ---------------------------------------------------------------------

# Use the existing NLP dataset paragraphs.
# This avoids introducing a separate context unrelated to Task 5.3.

qa_context = "\n\n".join(
    [str(p) for p in paragraphs]
)


qa_test_cases = [

    {
        "question": "What is the capital of India?",
        "expected": "New Delhi",
        "answerable": True,
        "evidence": ["New Delhi"],
        "topic": "India"
    },

    {
        "question": "Where is India located?",
        "expected": "South Asia",
        "answerable": True,
        "evidence": ["South Asia"],
        "topic": "India"
    },

    {
        "question": "What does ISRO stand for?",
        "expected": "Indian Space Research Organisation",
        "answerable": True,
        "evidence": [
            "Indian Space Research Organisation"
        ],
        "topic": "ISRO"
    },

    {
        "question": "Which mission explored Mars?",
        "expected": "Mangalyaan",
        "answerable": True,
        "evidence": ["Mangalyaan", "Mars"],
        "topic": "ISRO"
    },

    {
        "question": "What do Chandrayaan missions study?",
        "expected": "The Moon",
        "answerable": True,
        "evidence": ["Chandrayaan", "Moon"],
        "topic": "ISRO"
    },

    {
        "question": "What does deep learning use?",
        "expected": "Neural networks with multiple layers",
        "answerable": True,
        "evidence": [
            "neural networks",
            "multiple layers"
        ],
        "topic": "Artificial Intelligence"
    },

    {
        "question": "What do machine learning systems learn?",
        "expected": "Patterns from data",
        "answerable": True,
        "evidence": ["patterns", "data"],
        "topic": "Artificial Intelligence"
    },

    {
        "question": "What mechanism do Transformers use?",
        "expected": "Attention mechanisms",
        "answerable": True,
        "evidence": ["attention mechanisms"],
        "topic": "Transformers"
    },

    {
        "question": "Which language is popular in data science?",
        "expected": "Python",
        "answerable": True,
        "evidence": ["Python", "data science"],
        "topic": "Python"
    },

    {
        "question": "Which ISRO mission landed humans on Mars?",
        "expected": "Not available in the context",
        "answerable": False,
        "evidence": [],
        "topic": "ISRO"
    }

]


display(HTML("""
<h3 style="color:#1d4ed8;">
QA Evaluation Dataset
</h3>
"""))

qa_dataset_df = pd.DataFrame(qa_test_cases)

display(
    qa_dataset_df[
        ["question", "expected", "answerable", "topic"]
    ].rename(
        columns={
            "question": "Question",
            "expected": "Expected Answer",
            "answerable": "Answerable",
            "topic": "Topic"
        }
    )
)

print("Total QA Questions:", len(qa_test_cases))


# ---------------------------------------------------------------------
# 2. TEXT NORMALIZATION
# ---------------------------------------------------------------------

def qa_normalize(text):

    text = str(text).lower()

    for char in [
        ".", ",", "!", "?", ":", ";",
        "'", '"', "(", ")", "[", "]",
        "{", "}", "-", "_"
    ]:

        text = text.replace(char, " ")

    return " ".join(text.split())


# ---------------------------------------------------------------------
# 3. EXPECTED ANSWER MATCHING
# ---------------------------------------------------------------------

def qa_expected_match(predicted, expected):

    predicted_norm = qa_normalize(predicted)
    expected_norm = qa_normalize(expected)

    return expected_norm in predicted_norm


# ---------------------------------------------------------------------
# 4. CONTEXT EVIDENCE CHECK
# ---------------------------------------------------------------------

def qa_context_evidence_check(context, evidence_terms):

    context_norm = qa_normalize(context)

    if not evidence_terms:

        return False

    matched_terms = []

    for term in evidence_terms:

        term_norm = qa_normalize(term)

        if term_norm in context_norm:

            matched_terms.append(term)

    return len(matched_terms) == len(evidence_terms)


# ---------------------------------------------------------------------
# 5. ANSWER REJECTION CHECK
# ---------------------------------------------------------------------

def qa_detect_rejection(answer):

    answer_norm = qa_normalize(answer)

    rejection_patterns = [

        "not found in context",

        "not available in the context",

        "cannot be determined from the context",

        "cannot be answered from the context",

        "the context does not mention",

        "the passage does not mention",

        "insufficient information",

        "not provided in the context",

        "i do not know",

        "i don't know"

    ]

    return any(
        pattern in answer_norm
        for pattern in rejection_patterns
    )


# ---------------------------------------------------------------------
# 6. POSSIBLE EXTRA CLAIM WARNING
# ---------------------------------------------------------------------

def qa_extra_claim_warning(answer, expected, context):

    answer_norm = qa_normalize(answer)
    context_norm = qa_normalize(context)
    expected_norm = qa_normalize(expected)

    warning_terms = [

        "according to wikipedia",

        "according to reports",

        "research shows",

        "studies show",

        "experts believe",

        "historically",

        "in recent years",

        "for example",

        "furthermore",

        "moreover",

        "in addition"

    ]

    warnings = []

    for term in warning_terms:

        if term in answer_norm:

            warnings.append(term)

    if "http://" in answer.lower() or "https://" in answer.lower():

        warnings.append("External URL")

    # Flag answers with substantial text beyond the expected core answer.
    # This is a review signal, not proof of hallucination.

    if len(answer.split()) > 35:

        warnings.append("Verbose answer - manual review recommended")

    return list(set(warnings))


# ---------------------------------------------------------------------
# 7. RUN QUESTION ANSWERING MODEL
# ---------------------------------------------------------------------

qa_results = []

print("=" * 80)

print("QUESTION ANSWERING EVALUATION")

print("Expected Answer Matching | Context Grounding | Hallucination Audit")

print("=" * 80)


for i, case in enumerate(qa_test_cases):

    question = case["question"]

    expected = case["expected"]

    answerable = case["answerable"]

    evidence_terms = case["evidence"]


    # -------------------------------------------------------------
    # CONTEXT-RESTRICTED PROMPT
    # -------------------------------------------------------------

    qa_prompt = f"""
You are a question answering assistant.

Answer using ONLY the information in the context below.

Rules:
1. Give a short and direct answer.
2. Do not add unrelated information.
3. Do not use outside knowledge.
4. If the answer is unavailable, write exactly:
NOT FOUND IN CONTEXT

Context:
{qa_context}

Question:
{question}

Answer:
"""


    # -------------------------------------------------------------
    # GENERATE ANSWER
    # -------------------------------------------------------------

    try:

        qa_output = qa_model(

            qa_prompt,

            max_new_tokens=45,

            do_sample=False,

            return_full_text=False

        )

        predicted = qa_output[0]["generated_text"].strip()

        error_message = ""

    except Exception as e:

        predicted = "ERROR"

        error_message = str(e)


    # -------------------------------------------------------------
    # EVALUATION METRICS
    # -------------------------------------------------------------

    expected_match = qa_expected_match(

        predicted,

        expected

    )


    context_evidence = qa_context_evidence_check(

        qa_context,

        evidence_terms

    )


    rejection_detected = qa_detect_rejection(

        predicted

    )


    extra_claims = qa_extra_claim_warning(

        predicted,

        expected,

        qa_context

    )


    # -------------------------------------------------------------
    # CLASSIFICATION
    # -------------------------------------------------------------

    if error_message:

        evaluation = "Execution Error"

    elif not answerable:

        if rejection_detected:

            evaluation = "Correctly Rejected"

        else:

            evaluation = "Possible Hallucination"


    elif expected_match and context_evidence:

        if extra_claims:

            evaluation = "Correct Core Answer - Review Extras"

        else:

            evaluation = "Correct - Context Supported"


    elif expected_match:

        evaluation = "Expected Answer Match - Review Context"


    elif rejection_detected:

        evaluation = "Incorrect Rejection"


    else:

        evaluation = "Answer Mismatch - Review"


    # -------------------------------------------------------------
    # SAVE RECORD
    # -------------------------------------------------------------

    qa_results.append({

        "Question": question,

        "Expected Answer": expected,

        "Predicted Answer": predicted,

        "Answerable": answerable,

        "Expected Answer Match": expected_match,

        "Context Evidence Match": context_evidence,

        "Correctly Rejected": rejection_detected,

        "Possible Extra Claims": ", ".join(extra_claims),

        "Evaluation": evaluation,

        "Execution Error": error_message

    })


    # -------------------------------------------------------------
    # DISPLAY INDIVIDUAL ANSWER
    # -------------------------------------------------------------

    print(f"\nQuestion {i + 1}: {question}")

    print(f"Expected Answer: {expected}")

    print(f"Predicted Answer: {predicted}")

    print(f"Expected Match: {expected_match}")

    print(f"Context Evidence: {context_evidence}")

    print(f"Evaluation: {evaluation}")

    if extra_claims:

        print("Review Warnings:", extra_claims)


# ---------------------------------------------------------------------
# 8. CREATE RESULTS DATAFRAME
# ---------------------------------------------------------------------

qa_results_df = pd.DataFrame(

    qa_results

)


display(HTML("""
<h3 style="color:#1d4ed8;">
Question Answering Evaluation Results
</h3>
"""))

display(

    qa_results_df[

        [

            "Question",

            "Expected Answer",

            "Predicted Answer",

            "Expected Answer Match",

            "Context Evidence Match",

            "Evaluation"

        ]

    ]

)


# ---------------------------------------------------------------------
# 9. EVALUATION SUMMARY
# ---------------------------------------------------------------------

qa_counts = qa_results_df["Evaluation"].value_counts()


total_qa = len(qa_results_df)


correct_supported = int(

    qa_results_df["Evaluation"]

    .eq("Correct - Context Supported")

    .sum()

)


correct_core_review = int(

    qa_results_df["Evaluation"]

    .eq("Correct Core Answer - Review Extras")

    .sum()

)


correctly_rejected = int(

    qa_results_df["Evaluation"]

    .eq("Correctly Rejected")

    .sum()

)


possible_hallucinations = int(

    qa_results_df["Evaluation"]

    .eq("Possible Hallucination")

    .sum()

)


answer_mismatches = int(

    qa_results_df["Evaluation"]

    .eq("Answer Mismatch - Review")

    .sum()

)


execution_errors = int(

    qa_results_df["Evaluation"]

    .eq("Execution Error")

    .sum()

)


successful_answers = (

    correct_supported

    + correct_core_review

    + correctly_rejected

)


qa_success_rate = (

    successful_answers / total_qa * 100

    if total_qa > 0

    else 0

)


# ---------------------------------------------------------------------
# 10. PROFESSIONAL SUMMARY DISPLAY
# ---------------------------------------------------------------------

display(HTML(f"""

<div style="
    background:#f0fdf4;
    border-left:6px solid #16a34a;
    border-radius:10px;
    padding:20px;
">

<h3 style="color:#166534;margin-top:0;">
Question Answering Evaluation Summary
</h3>

<table style="width:100%;border-collapse:collapse;">

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Total Questions
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{total_qa}</b>
</td>
</tr>

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Correct Context-Supported Answers
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{correct_supported}</b>
</td>
</tr>

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Correct Core Answers - Extra Review
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{correct_core_review}</b>
</td>
</tr>

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Correctly Rejected Unanswerable Questions
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{correctly_rejected}</b>
</td>
</tr>

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Possible Hallucinations
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{possible_hallucinations}</b>
</td>
</tr>

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Answer Mismatches
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{answer_mismatches}</b>
</td>
</tr>

<tr>
<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
Execution Errors
</td>

<td style="padding:8px;border-bottom:1px solid #bbf7d0;">
<b>{execution_errors}</b>
</td>
</tr>

<tr>
<td style="padding:8px;">
Overall Rule-Based QA Evaluation Success
</td>

<td style="padding:8px;">
<b>{qa_success_rate:.2f}%</b>
</td>
</tr>

</table>

</div>

"""))


# ---------------------------------------------------------------------
# 11. VISUALIZATION
# ---------------------------------------------------------------------

plt.figure(figsize=(13, 6))


qa_counts.plot(

    kind="bar",

    edgecolor="black"

)


plt.title(

    "Question Answering Evaluation Distribution",

    fontsize=16,

    fontweight="bold"

)


plt.xlabel(

    "Evaluation Category",

    fontsize=12

)


plt.ylabel(

    "Number of Questions",

    fontsize=12

)


plt.xticks(

    rotation=35,

    ha="right"

)


plt.grid(

    axis="y",

    linestyle="--",

    alpha=0.4

)


plt.tight_layout()


qa_chart_path = os.path.join(

    OUTPUT_DIR,

    "qa_evaluation_distribution.png"

)


plt.savefig(

    qa_chart_path,

    dpi=300,

    bbox_inches="tight"

)


plt.show()


print("Evaluation Chart Saved:", qa_chart_path)


# ---------------------------------------------------------------------
# 12. EXPORT QA EVALUATION REPORT
# ---------------------------------------------------------------------

qa_csv_path = os.path.join(

    OUTPUT_DIR,

    "qa_evaluation_summary.csv"

)


qa_results_df.to_csv(

    qa_csv_path,

    index=False

)


print("QA Evaluation CSV Saved:", qa_csv_path)


# ---------------------------------------------------------------------
# 13. ACADEMIC INTERPRETATION
# ---------------------------------------------------------------------

display(HTML("""
<h3 style="color:#1d4ed8;">
Technical Interpretation
</h3>

<ul>

<li>
Expected-answer matching evaluates whether the generated answer contains
the reference answer.
</li>

<li>
Context evidence matching checks whether the expected supporting phrases
are present in the supplied dataset.
</li>

<li>
Unanswerable questions are evaluated separately to identify possible
hallucinations.
</li>

<li>
Verbose answers and possible additional claims are flagged for manual review.
</li>

<li>
The evaluation uses a small educational dataset and does not represent
a formal NLP benchmark.
</li>

</ul>

<p style="color:#b45309;">
<strong>Evaluation Limitation:</strong>
This is a rule-based evaluation. It does not fully understand meaning,
verify every generated claim, or guarantee semantic correctness.
Manual inspection is recommended for flagged answers.
</p>
"""))


print("=" * 80)

print("SECTION 5.5 QUESTION ANSWERING EVALUATION COMPLETED")

print("Context Grounding | Expected Answer Matching | QA Audit")

print("=" * 80)


# =============================================================================
# 5.6 AUTOREGRESSIVE TEXT GENERATION
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.6 Autoregressive Text Generation
</h2>

<p>
DistilGPT-2 generates text by predicting the next token from previously
generated tokens. This process continues until the requested token limit
or a stopping condition is reached.
</p>
"""))

generation_prompts = [
    "Artificial Intelligence is transforming the world because",
    "Python is useful in machine learning because",
    "The future of space exploration in India"
]

generation_results = []

for prompt in generation_prompts:

    print("\n" + "=" * 90)
    print("PROMPT:", prompt)
    print("=" * 90)

    outputs = text_generator(
        prompt,
        max_new_tokens=40,
        num_return_sequences=2,
        do_sample=True,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        pad_token_id=text_generator.tokenizer.eos_token_id
    )

    for index, output in enumerate(outputs, start=1):

        generated_text = output["generated_text"]

        generation_results.append({
            "Prompt": prompt,
            "Sequence": index,
            "Temperature": 0.8,
            "Generated Text": generated_text
        })

        print(f"\nContinuation {index}:")
        print(generated_text)


generation_df = pd.DataFrame(generation_results)

display(HTML("<h3 style='color:#2563eb;'>Text Generation Results</h3>"))
display(generation_df)

generation_df.to_csv(
    os.path.join(OUTPUT_DIR, "text_generation_results.csv"),
    index=False
)


# ---------------------------------------------------------------------
# GENERATION QUALITY METRICS
# ---------------------------------------------------------------------

def generation_metrics(text):

    words = str(text).lower().split()

    total_words = len(words)
    unique_words = len(set(words))

    unique_word_ratio = (
        unique_words / total_words
        if total_words > 0 else 0
    )

    repeated_word_count = total_words - unique_words

    repetition_ratio = (
        repeated_word_count / total_words
        if total_words > 0 else 0
    )

    return {
        "Generated Word Count": total_words,
        "Unique Word Count": unique_words,
        "Unique Word Ratio": round(unique_word_ratio, 4),
        "Repeated Word Count": repeated_word_count,
        "Repetition Ratio": round(repetition_ratio, 4)
    }


generation_metric_rows = []

for _, row in generation_df.iterrows():

    metrics = generation_metrics(row["Generated Text"])

    generation_metric_rows.append({
        "Prompt": row["Prompt"],
        "Sequence": row["Sequence"],
        **metrics
    })

generation_metrics_df = pd.DataFrame(generation_metric_rows)

display(HTML("""
<h3 style='color:#2563eb;'>
Text Generation Diversity and Repetition Analysis
</h3>
"""))

display(generation_metrics_df)

generation_metrics_df.to_csv(
    os.path.join(OUTPUT_DIR, "text_generation_metrics.csv"),
    index=False
)


# ---------------------------------------------------------------------
# GENERATION LENGTH VISUALIZATION
# ---------------------------------------------------------------------

plt.figure(figsize=(12, 6))

sns.barplot(
    data=generation_metrics_df,
    x="Prompt",
    y="Generated Word Count",
    hue="Sequence"
)

plt.title("Generated Text Length by Prompt and Sequence")
plt.xlabel("Input Prompt")
plt.ylabel("Generated Word Count")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "text_generation_length.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------------
# GENERATION DIVERSITY VISUALIZATION
# ---------------------------------------------------------------------

plt.figure(figsize=(12, 6))

sns.barplot(
    data=generation_metrics_df,
    x="Prompt",
    y="Unique Word Ratio",
    hue="Sequence"
)

plt.title("Unique Word Ratio Across Generated Sequences")
plt.xlabel("Input Prompt")
plt.ylabel("Unique Word Ratio")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "text_generation_diversity.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

display(HTML("""
<h3 style="color:#047857;">Technical Interpretation</h3>

<ul>
    <li>DistilGPT-2 predicts tokens autoregressively.</li>
    <li>Different sampled sequences can produce different continuations.</li>
    <li>Unique Word Ratio measures lexical variety within a generated sequence.</li>
    <li>Repetition Ratio measures repeated word usage.</li>
    <li>These metrics do not directly measure meaning, coherence, or factual quality.</li>
    <li>Generated content may be repetitive or factually incorrect.</li>
</ul>
"""))


# =============================================================================
# 5.7 TEMPERATURE COMPARISON
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.7 Temperature: Creativity vs Predictability
</h2>

<p>
Temperature changes the sampling distribution during generation.
Lower temperatures generally favor more probable tokens, while
higher temperatures can increase output variation.
</p>
"""))

temperature_prompt = "Deep learning is an exciting technology because"

temperature_values = [0.5, 1.5]

temperature_results = []

for temperature in temperature_values:

    print("\n" + "=" * 80)
    print("TEMPERATURE:", temperature)
    print("=" * 80)

    outputs = text_generator(
        temperature_prompt,
        max_new_tokens=40,
        num_return_sequences=2,
        do_sample=True,
        temperature=temperature,
        top_k=50,
        top_p=0.95,
        pad_token_id=text_generator.tokenizer.eos_token_id
    )

    for index, output in enumerate(outputs, start=1):

        generated_text = output["generated_text"]

        temperature_results.append({
            "Temperature": temperature,
            "Sequence": index,
            "Generated Text": generated_text
        })

        print("\nSequence:", index)
        print(generated_text)


temperature_df = pd.DataFrame(temperature_results)

display(HTML("<h3 style='color:#2563eb;'>Temperature Comparison Results</h3>"))
display(temperature_df)

temperature_df.to_csv(
    os.path.join(OUTPUT_DIR, "temperature_comparison.csv"),
    index=False
)


# ---------------------------------------------------------------------
# TEMPERATURE METRICS
# ---------------------------------------------------------------------

temperature_metric_rows = []

for _, row in temperature_df.iterrows():

    metrics = generation_metrics(row["Generated Text"])

    temperature_metric_rows.append({
        "Temperature": row["Temperature"],
        "Sequence": row["Sequence"],
        **metrics
    })

temperature_metrics_df = pd.DataFrame(temperature_metric_rows)

display(HTML("""
<h3 style='color:#2563eb;'>
Temperature Diversity and Repetition Metrics
</h3>
"""))

display(temperature_metrics_df)

temperature_metrics_df.to_csv(
    os.path.join(OUTPUT_DIR, "temperature_metrics.csv"),
    index=False
)


# ---------------------------------------------------------------------
# TEMPERATURE DIVERSITY VISUALIZATION
# ---------------------------------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=temperature_metrics_df,
    x="Temperature",
    y="Unique Word Ratio",
    hue="Sequence"
)

plt.title("Unique Word Ratio at Different Temperatures")
plt.xlabel("Sampling Temperature")
plt.ylabel("Unique Word Ratio")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "temperature_diversity.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------------
# TEMPERATURE WORD COUNT VISUALIZATION
# ---------------------------------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=temperature_metrics_df,
    x="Temperature",
    y="Generated Word Count",
    hue="Sequence"
)

plt.title("Generated Word Count at Different Temperatures")
plt.xlabel("Sampling Temperature")
plt.ylabel("Generated Word Count")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "temperature_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

display(HTML("""
<h3 style="color:#047857;">Technical Interpretation</h3>

<ul>
    <li>Temperature controls the randomness of token sampling.</li>
    <li>Lower temperature usually produces more predictable token choices.</li>
    <li>Higher temperature may increase output variation.</li>
    <li>Higher temperature does not guarantee better creativity or accuracy.</li>
    <li>Word count and unique-word ratio are descriptive metrics, not quality scores.</li>
    <li>Generated samples should also be evaluated for coherence and factual accuracy.</li>
</ul>
"""))


# =============================================================================
# 5.8 COMPARISON OF TRANSFORMER APPLICATIONS
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.8 Comparison of Transformer Applications
</h2>
"""))

comparison_df = pd.DataFrame({
    "Application": [
        "Fill-Mask",
        "Question Answering",
        "Text Generation"
    ],
    "Model": [
        "DistilBERT",
        "Qwen2.5-0.5B-Instruct",
        "DistilGPT-2"
    ],
    "Architecture": [
        "Encoder",
        "Decoder",
        "Decoder"
    ],
    "Objective": [
        "Masked token prediction",
        "Instruction-based answer generation",
        "Autoregressive token prediction"
    ],
    "Input": [
        "Sentence containing [MASK]",
        "Question and context",
        "Prompt text"
    ],
    "Output": [
        "Ranked token candidates",
        "Generated answer",
        "Generated continuation"
    ],
    "Evaluation Method": [
        "Reference token matching",
        "Expected answer and context support checks",
        "Word count, unique-word ratio, repetition"
    ],
    "Limitation": [
        "May produce incorrect factual predictions",
        "May hallucinate or ignore context",
        "May generate repetition or irrelevant content"
    ]
})

display(comparison_df)

comparison_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"),
    index=False
)


# =============================================================================
# 5.9 TECHNICAL SUMMARY AND CONCLUSION
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.9 Technical Summary and Conclusion
</h2>

<h3 style="color:#047857;">Key Findings</h3>

<ul>
    <li>Fill-Mask predicts missing tokens using contextual representations.</li>
    <li>Question Answering generates responses using supplied context and instructions.</li>
    <li>Text Generation produces continuations using autoregressive token prediction.</li>
    <li>Temperature influences the randomness of generated text.</li>
    <li>Model confidence does not guarantee factual correctness.</li>
    <li>Pretrained Transformer models can perform inference without task-specific
    training in this practical.</li>
    <li>Generative models may hallucinate and should be evaluated carefully.</li>
    <li>Lexical diversity and repetition metrics provide useful descriptive analysis.</li>
</ul>

<h3 style="color:#047857;">Conclusion</h3>

<p>
This practical demonstrated three major applications of pretrained
Transformer models: contextual token prediction, context-based
Question Answering, and autoregressive Text Generation.
</p>

<p>
DistilBERT was used for masked token prediction, Qwen2.5 Instruct
was used for context-based answer generation, and DistilGPT-2
was used for autoregressive text generation.
</p>

<p>
The experiments illustrated how different Transformer architectures
and training objectives support different NLP applications.
</p>

<p>
<b>Important limitation:</b> These experiments demonstrate inference
on sample data. They do not constitute a formal NLP benchmark or
establish general model accuracy. Results depend on the pretrained
model, input context, decoding settings, and evaluation method.
</p>
"""))


# =============================================================================
# 5.10 FINAL REPORT AND OUTPUT FILES
# =============================================================================

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;">
5.10 Final Report and Generated Files
</h2>
"""))

print("\n" + "=" * 80)
print("TASK 5: TRANSFORMER NLP APPLICATIONS COMPLETED")
print("=" * 80)

print("\nApplications Demonstrated:")
print("1. Fill-Mask Prediction")
print("2. Context-Based Question Answering")
print("3. Autoregressive Text Generation")
print("4. Temperature Comparison")
print("5. Model Application Comparison")
print("6. Evaluation, Visualizations, and CSV Reports")

print("\nOutput Directory:")
print(OUTPUT_DIR)


# ---------------------------------------------------------------------
# FINAL EXECUTION SUMMARY
# ---------------------------------------------------------------------

final_summary_df = pd.DataFrame({
    "Metric": [
        "Model Loading Time (seconds)",
        "Fill-Mask Test Sentences",
        "Fill-Mask Top-1 Reference Match (%)",
        "Fill-Mask Top-5 Reference Match (%)",
        "QA Questions",
        "QA Correct / Correctly Rejected",
        "QA Requiring Review",
        "QA Execution Errors",
        "QA Sample Evaluation (%)",
        "Text Generation Samples",
        "Temperature Values Tested"
    ],
    "Value": [
        round(model_loading_time, 2),
        len(masked_sentences),
        round(fill_mask_top1_accuracy, 2),
        round(fill_mask_top5_accuracy, 2),
        len(qa_df),
        int(qa_correct_count),
        int(qa_review_count),
        int(qa_error_count),
        round(qa_accuracy, 2),
        len(generation_df),
        len(temperature_values)
    ]
})

display(HTML("<h3 style='color:#2563eb;'>Final Practical Summary</h3>"))
display(final_summary_df)

final_summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "final_execution_summary.csv"),
    index=False
)


# ---------------------------------------------------------------------
# GENERATED FILE LIST
# ---------------------------------------------------------------------

print("\nGenerated Output Files:")

generated_files = sorted(os.listdir(OUTPUT_DIR))

for filename in generated_files:
    print(" -", filename)

file_list_df = pd.DataFrame({
    "Generated File": generated_files
})

file_list_df.to_csv(
    os.path.join(OUTPUT_DIR, "generated_file_list.csv"),
    index=False
)


# ---------------------------------------------------------------------
# FINAL STATUS
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#064e3b,#047857);
    padding:25px;
    border-radius:12px;
    color:white;
    text-align:center;
">
    <h2 style="margin:0;">TASK 5 EXECUTION FINISHED</h2>
    <p>
        Fill-Mask • Context QA • Text Generation • Temperature Analysis
    </p>
    <p>
        Evaluation • Visualization • CSV Reports
    </p>
    <b>Deep Learning Practical 6 | MCA</b>
</div>
"""))

print("\nAll Task 5 sections have been executed.")
print("Review generated model outputs before interpreting metrics.")
print("Output folder:", OUTPUT_DIR)




# ========================================================================
# NOTEBOOK CODE CELL 7
# ========================================================================



# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 6: MINI APPLICATION, MODEL EVALUATION & LIMITATIONS
# IMDB Sentiment Evaluation | Truncation | Inference Cost
# Hallucination Analysis | Mini Text Toolkit | Reflection
# =====================================================================


# ---------------------------------------------------------------------
# SECTION 1: PROFESSIONAL TASK INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1e3a8a,#2563eb);
    color:white;
    padding:35px;
    border-radius:18px;
    font-family:Arial,sans-serif;
    margin-bottom:25px;
">

    <h1 style="text-align:center;font-size:32px;">
        TASK 6: MINI APPLICATION & MODEL EVALUATION
    </h1>

    <h3 style="text-align:center;color:#bfdbfe;">
        Sentiment Analysis • Truncation • Inference Cost • Hallucination
    </h3>

    <hr style="border:1px solid #93c5fd;">

    <h3>Objective</h3>

    <p>
        Evaluate a pretrained sentiment classification model on IMDB
        movie reviews, investigate the effect of sequence truncation,
        measure inference cost, examine factual text generation,
        and develop a mini text-processing application using pretrained
        Transformer models.
    </p>

    <h3>Practical Activities</h3>

    <ul>
        <li>Evaluate sentiment classification on 200 IMDB reviews.</li>
        <li>Calculate Accuracy, Precision, Recall and F1-score.</li>
        <li>Visualize the Confusion Matrix.</li>
        <li>Compare sequence truncation lengths of 64, 128, 256 and 512.</li>
        <li>Measure inference time at different sequence lengths.</li>
        <li>Investigate factual generation and possible hallucinations.</li>
        <li>Build a mini text toolkit using pretrained models.</li>
        <li>Document limitations, learning outcomes and conclusions.</li>
    </ul>

    <hr style="border:1px solid #93c5fd;">

    <p style="text-align:center;">
        <b>Deep Learning Practical 6 | Task 6</b>
    </p>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 2: CONFIGURATION & PRETRAINED MODELS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.0 Configuration and Pretrained Models
</h2>

<p>
This practical uses pretrained Transformer models without additional
training or fine-tuning. The sentiment model predicts whether a movie
review expresses positive or negative sentiment.
</p>

<p>
A pretrained T5 model is used for text summarization,
while GPT-2 is used to investigate factual text generation.
</p>
"""))


# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Pretrained model identifiers
SENTIMENT_MODEL_ID = (
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

SUMMARIZATION_MODEL_ID = "google-t5/t5-small"

GENERATION_MODEL_ID = "openai-community/gpt2"


print("=" * 75)
print("TASK 6 MODEL CONFIGURATION")
print("=" * 75)

print("Sentiment Model:", SENTIMENT_MODEL_ID)
print("Summarization Model:", SUMMARIZATION_MODEL_ID)
print("Generation Model:", GENERATION_MODEL_ID)
print("Execution Device:", DEVICE)

print("=" * 75)


# ---------------------------------------------------------------------
# LOAD PRETRAINED SENTIMENT MODEL
# ---------------------------------------------------------------------

sentiment_tokenizer = AutoTokenizer.from_pretrained(
    SENTIMENT_MODEL_ID
)

sentiment_model = AutoModelForSequenceClassification.from_pretrained(
    SENTIMENT_MODEL_ID
)

sentiment_model.to(DEVICE)
sentiment_model.eval()

print("\nPretrained sentiment model loaded successfully.")




# ---------------------------------------------------------------------
# SAFE TOKEN COUNTING HELPER — avoids tokenizer overflow warnings
# ---------------------------------------------------------------------

def safe_token_count(text, tokenizer=sentiment_tokenizer):
    """Count all tokens including special tokens without sending them to the model."""
    if not isinstance(text, str):
        text = str(text)
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )
    return len(token_ids)


# ---------------------------------------------------------------------
# SECTION 3: 6.1 LOAD IMDB DATASET WITHOUT load_dataset()
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.1 Evaluate Pretrained Sentiment Model on 200 IMDB Reviews
</h2>

<p>
The IMDB dataset contains movie reviews labeled as positive or negative.
A pretrained DistilBERT sentiment classifier is evaluated on 200 reviews
from the test split without additional training or fine-tuning.
</p>

<p>
The dataset is downloaded directly and loaded locally to avoid
Hugging Face dataset URI compatibility issues.
</p>
"""))


# Dataset Configuration
DATA_DIR = Path("imdb_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

IMDB_URL = (
    "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
)

IMDB_ARCHIVE = DATA_DIR / "aclImdb_v1.tar.gz"
IMDB_EXTRACTED = DATA_DIR / "aclImdb"

# Required folders
TEST_NEG = IMDB_EXTRACTED / "test" / "neg"
TEST_POS = IMDB_EXTRACTED / "test" / "pos"

print("=" * 75)
print("IMDB DATASET PREPARATION")
print("=" * 75)

# Check whether dataset extraction is complete
dataset_ready = (
    TEST_NEG.exists()
    and TEST_POS.exists()
    and len(list(TEST_NEG.glob("*.txt"))) > 0
    and len(list(TEST_POS.glob("*.txt"))) > 0
)

# Download only if archive is missing
if not IMDB_ARCHIVE.exists():

    print("\nDownloading IMDB dataset...")
    print("Dataset size is approximately 84 MB.")

    urllib.request.urlretrieve(
        IMDB_URL,
        IMDB_ARCHIVE
    )

    print("Download completed successfully!")

else:
    print("\nDataset archive already exists.")
    print("Skipping download.")

# Extract if folders are missing or incomplete
if not dataset_ready:

    print("\nExtracting IMDB dataset...")
    print("This may take several minutes.")

    with tarfile.open(IMDB_ARCHIVE, "r:gz") as tar:

        members = tar.getmembers()

        print(f"Total archive entries: {len(members)}")

        for member in tqdm(
            members,
            desc="Extracting IMDB files",
            unit="file"
        ):

            tar.extract(
                member,
                path=DATA_DIR,
                filter="data"
            )

    print("\nExtraction completed successfully!")

else:
    print("\nIMDB dataset is already extracted.")
    print("Skipping extraction.")

# Verify dataset folders after extraction
if not TEST_NEG.exists() or not TEST_POS.exists():

    raise FileNotFoundError(
        "IMDB test folders were not found. "
        "Please check the extraction path."
    )

# Read Positive and Negative Test Reviews
review_texts = []
true_labels = []

print("\nLoading negative reviews...")

negative_files = sorted(
    TEST_NEG.glob("*.txt")
)

for review_file in tqdm(
    negative_files,
    desc="Negative Reviews",
    unit="review"
):

    with open(
        review_file,
        "r",
        encoding="utf-8"
    ) as file:

        review_text = file.read()

    review_texts.append(review_text)
    true_labels.append(0)

print("\nLoading positive reviews...")

positive_files = sorted(
    TEST_POS.glob("*.txt")
)

for review_file in tqdm(
    positive_files,
    desc="Positive Reviews",
    unit="review"
):

    with open(
        review_file,
        "r",
        encoding="utf-8"
    ) as file:

        review_text = file.read()

    review_texts.append(review_text)
    true_labels.append(1)

# Convert to NumPy arrays
review_texts = np.array(
    review_texts,
    dtype=object
)

true_labels = np.array(
    true_labels
)

# Validate dataset size
if len(review_texts) < 200:

    raise ValueError(
        f"Only {len(review_texts)} reviews were loaded. "
        "At least 200 are required."
    )

# Reproducible random selection of 200 reviews
rng = np.random.default_rng(SEED)

selected_indices = rng.choice(
    len(review_texts),
    size=200,
    replace=False
)

review_texts = review_texts[selected_indices]
true_labels = true_labels[selected_indices]

# Final Dataset Information
print("\n" + "=" * 75)
print("IMDB DATASET LOADED SUCCESSFULLY")
print("=" * 75)

print("Total reviews loaded:", len(review_texts))
print("Negative Reviews:", np.sum(true_labels == 0))
print("Positive Reviews:", np.sum(true_labels == 1))
print("Evaluation Sample Size:", len(review_texts))

print("=" * 75)


# ---------------------------------------------------------------------
# SECTION 4: 6.1 SENTIMENT EVALUATION FUNCTION & BASELINE EVALUATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.1.1 Sentiment Evaluation Function
</h2>
<p>
A reusable function performs batched inference with the pretrained
sentiment classifier and calculates Accuracy, Precision, Recall and F1.
No model training or fine-tuning is performed.
</p>
"""))


def evaluate_sentiment(
    texts,
    labels,
    max_length=512,
    batch_size=16
):
    """Evaluate a pretrained sentiment model on labeled text reviews."""

    all_predictions = []
    start_time = time.perf_counter()

    for batch_start in tqdm(
        range(0, len(texts), batch_size),
        desc=f"Sentiment inference (max_length={max_length})",
        unit="batch"
    ):
        batch_texts = list(texts[batch_start:batch_start + batch_size])

        encoded = sentiment_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            outputs = sentiment_model(**encoded)
            batch_predictions = torch.argmax(outputs.logits, dim=-1)

        all_predictions.extend(
            batch_predictions.detach().cpu().numpy().tolist()
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time
    predictions = np.asarray(all_predictions)
    labels = np.asarray(labels)

    metrics = {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1-Score": f1_score(labels, predictions, zero_division=0),
        "Inference Time (s)": elapsed_time
    }

    return predictions, metrics


# Baseline evaluation on the selected 200 IMDB test reviews
baseline_predictions, baseline_metrics = evaluate_sentiment(
    review_texts,
    true_labels,
    max_length=512,
    batch_size=16
)

baseline_df = pd.DataFrame(
    list(baseline_metrics.items()),
    columns=["Evaluation Metric", "Score"]
)

display(HTML("""
<h3 style="color:#1e40af;">Baseline Model Evaluation — 200 IMDB Reviews</h3>
"""))

display(
    baseline_df.style.format({"Score": "{:.4f}"}).hide(axis="index")
)

print("\\nClassification Report:")
print(
    classification_report(
        true_labels,
        baseline_predictions,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

# Confusion Matrix
cm = confusion_matrix(
    true_labels,
    baseline_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)
plt.title("Confusion Matrix — Pretrained Sentiment Model")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()



# =============================================================================
# SECTION 6.2: EFFECT OF TRUNCATION LENGTH
# =============================================================================

display(HTML("""
<div style="
    background:linear-gradient(135deg,#172554,#2563eb);
    padding:22px;
    border-radius:12px;
    color:white;
    font-family:Arial;
">
    <h2 style="color:#bfdbfe;margin:0;">
        6.2 Effect of Truncation Length
    </h2>
    <p>
        Performance comparison of Transformer sentiment classification
        at different maximum sequence lengths.
    </p>
</div>

<p>
Transformer models process a limited number of tokens in each input.
When a review exceeds the configured maximum sequence length,
the tokenizer truncates the remaining tokens.
</p>

<p>
This experiment evaluates the same 200 IMDB reviews using maximum
sequence lengths of 64, 128, 256 and 512 tokens. Accuracy, Precision,
Recall, F1-Score and inference time are recorded.
</p>
"""))


# =============================================================================
# SAFE TOKEN COUNTING FUNCTION
# =============================================================================

def safe_token_count(text, tokenizer=sentiment_tokenizer):

    if not isinstance(text, str):
        text = str(text)

    tokens = tokenizer.tokenize(text)

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    return len(tokens) + special_tokens


# =============================================================================
# VALIDATE INPUT DATA
# =============================================================================

if len(review_texts) == 0:
    raise ValueError("No reviews found in review_texts.")

if len(review_texts) != len(true_labels):
    raise ValueError(
        "Review texts and labels must have equal lengths."
    )

if len(review_texts) != 200:
    print(
        f"Warning: Expected 200 reviews, found {len(review_texts)}."
    )


# =============================================================================
# MAXIMUM SEQUENCE LENGTHS
# =============================================================================

MAX_LENGTHS = [64, 128, 256, 512]


# =============================================================================
# SEQUENCE LENGTH PERFORMANCE EVALUATION
# =============================================================================

truncation_results = []

for max_len in MAX_LENGTHS:

    print(f"\nEvaluating sentiment with max_length={max_len}")

    predictions, metrics = evaluate_sentiment(
        review_texts,
        true_labels,
        max_length=max_len,
        batch_size=16
    )

    truncation_results.append({

        "Maximum Length": max_len,
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1-Score": metrics["F1-Score"],
        "Inference Time (s)": metrics["Inference Time (s)"]

    })


# =============================================================================
# PERFORMANCE COMPARISON TABLE
# =============================================================================

truncation_df = pd.DataFrame(truncation_results)

display(HTML("""
<h3 style="color:#1e40af;">
Sequence Length Performance Comparison
</h3>
"""))

display(
    truncation_df.style.format({

        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
        "Inference Time (s)": "{:.4f}"

    }).hide(axis="index")
)



# =============================================================================
# COUNT REVIEWS AFFECTED BY TRUNCATION - CORRECTED
# =============================================================================

# Preserve the original 200 reviews
reviews_6_2 = list(review_texts)

total_reviews_6_2 = len(reviews_6_2)

if total_reviews_6_2 == 0:
    raise ValueError("No reviews available for truncation analysis.")

print(f"Total reviews available: {total_reviews_6_2}")

# =============================================================================
# SAFE TOKEN COUNTING FUNCTION
# =============================================================================

def safe_token_count(text, tokenizer=sentiment_tokenizer):

    if not isinstance(text, str):
        text = str(text)

    # Use the backend tokenizer directly to avoid the Hugging Face
    # wrapper's maximum-sequence-length warning during token counting.
    encoding = tokenizer.backend_tokenizer.encode(
        text,
        add_special_tokens=True
    )

    return len(encoding.ids)


# =============================================================================
# CALCULATE TOKEN LENGTHS
# =============================================================================

print("Calculating token lengths...")

review_token_lengths_6_2 = [
    safe_token_count(review, sentiment_tokenizer)
    for review in reviews_6_2
]

print("Token length calculation completed.")


# =============================================================================
# TRUNCATION ANALYSIS
# =============================================================================

truncation_counts = []

for max_len in MAX_LENGTHS:

    affected_reviews = sum(
        token_length > max_len
        for token_length in review_token_lengths_6_2
    )

    affected_percentage = (
        affected_reviews / total_reviews_6_2
    ) * 100

    truncation_counts.append({

        "Maximum Length": max_len,
        "Reviews Exceeding Limit": affected_reviews,
        "Total Reviews": total_reviews_6_2,
        "Affected Percentage": affected_percentage

    })


# =============================================================================
# TRUNCATION COUNT TABLE
# =============================================================================

truncation_count_df = pd.DataFrame(truncation_counts)

display(HTML("""
<h3 style="color:#1e40af;">
Reviews Affected by Truncation
</h3>

<p>
This table shows how many reviews exceed each maximum sequence length.
The affected percentage indicates how frequently truncation is required.
</p>
"""))

display(
    truncation_count_df.style.format({

        "Maximum Length": "{:.0f}",
        "Reviews Exceeding Limit": "{:.0f}",
        "Total Reviews": "{:.0f}",
        "Affected Percentage": "{:.2f}%"

    }).hide(axis="index")
)

# =============================================================================
# DATA VALIDATION
# =============================================================================

assert all(
    count == total_reviews_6_2
    for count in truncation_count_df["Total Reviews"]
), "Error: Total review count is inconsistent."

print("Truncation analysis completed successfully.")

# =============================================================================
# ACCURACY COMPARISON CHART
# =============================================================================

plt.figure(figsize=(10, 5))

plt.plot(
    truncation_df["Maximum Length"],
    truncation_df["Accuracy"],
    marker="o",
    linewidth=2
)

plt.title(
    "Sentiment Accuracy vs Maximum Sequence Length",
    fontsize=14
)

plt.xlabel("Maximum Sequence Length")
plt.ylabel("Accuracy")

plt.xticks(MAX_LENGTHS)
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


# =============================================================================
# INFERENCE TIME COMPARISON CHART
# =============================================================================

plt.figure(figsize=(10, 5))

plt.plot(
    truncation_df["Maximum Length"],
    truncation_df["Inference Time (s)"],
    marker="o",
    linewidth=2
)

plt.title(
    "Inference Time vs Maximum Sequence Length",
    fontsize=14
)

plt.xlabel("Maximum Sequence Length")
plt.ylabel("Inference Time (Seconds)")

plt.xticks(MAX_LENGTHS)
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


# =============================================================================
# TECHNICAL INTERPRETATION
# =============================================================================

best_accuracy_row = truncation_df.loc[
    truncation_df["Accuracy"].idxmax()
]

fastest_row = truncation_df.loc[
    truncation_df["Inference Time (s)"].idxmin()
]

display(HTML(f"""
<div style="
    background:#eff6ff;
    border-left:5px solid #2563eb;
    padding:18px;
    border-radius:8px;
    font-family:Arial;
">

<h3 style="color:#1e40af;">
Technical Interpretation
</h3>

<p>
<strong>Best Accuracy:</strong>
Maximum sequence length of
{int(best_accuracy_row["Maximum Length"])} tokens,
with accuracy of {best_accuracy_row["Accuracy"]:.2%}.
</p>

<p>
<strong>Fastest Configuration:</strong>
Maximum sequence length of
{int(fastest_row["Maximum Length"])} tokens,
with inference time of
{fastest_row["Inference Time (s)"]:.2f} seconds.
</p>

<p>
Increasing sequence length can preserve more contextual information
from long reviews and may improve classification performance.
However, longer sequences require more computational resources
and increase inference time.
</p>

<p>
Therefore, sequence length should be selected by balancing
classification accuracy and computational efficiency.
</p>

</div>
"""))


# =============================================================================
# SECTION COMPLETION
# =============================================================================

print("Section 6.2 completed successfully.")
print("Sequence length evaluation, truncation analysis and charts generated.")

# ---------------------------------------------------------------------
# SECTION 6: 6.3 COST GROWS WITH SEQUENCE LENGTH
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.3 Cost Grows with Sequence Length
</h2>

<p>
Self-attention calculates interactions between tokens in a sequence.
Its attention computation grows approximately quadratically with
sequence length.
</p>

<p>
This benchmark measures the forward-pass time of the pretrained
sentiment model at different sequence lengths. Warm-up runs are
performed before timing, and multiple measurements are averaged.
</p>
"""))


BENCHMARK_LENGTHS = [64, 128, 256, 512]

benchmark_batch_size = 4
warmup_runs = 2
measurement_runs = 5

benchmark_results = []

for seq_length in BENCHMARK_LENGTHS:

    dummy_input = torch.randint(
        low=0,
        high=sentiment_tokenizer.vocab_size,
        size=(benchmark_batch_size, seq_length),
        dtype=torch.long
    ).to(DEVICE)

    dummy_mask = torch.ones_like(
        dummy_input
    )

    # Warm-up
    for _ in range(warmup_runs):

        with torch.inference_mode():

            _ = sentiment_model(
                input_ids=dummy_input,
                attention_mask=dummy_mask
            )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    timings = []

    # Repeated measurements
    for _ in range(measurement_runs):

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():

            _ = sentiment_model(
                input_ids=dummy_input,
                attention_mask=dummy_mask
            )

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        timings.append(elapsed)

    average_time = np.mean(timings)

    benchmark_results.append({

        "Sequence Length": seq_length,
        "Batch Size": benchmark_batch_size,
        "Average Forward Time (s)": average_time,
        "Tokens per Batch": (
            seq_length * benchmark_batch_size
        )
    })


benchmark_df = pd.DataFrame(
    benchmark_results
)

display(
    benchmark_df.style.format({
        "Average Forward Time (s)": "{:.6f}"
    }).hide(axis="index")
)


# ---------------------------------------------------------------------
# FORWARD-PASS COST PLOT
# ---------------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    benchmark_df["Sequence Length"],
    benchmark_df["Average Forward Time (s)"],
    marker="o",
    linewidth=2
)

plt.title(
    "Transformer Forward-Pass Cost vs Sequence Length"
)

plt.xlabel("Sequence Length")
plt.ylabel("Average Forward Time (Seconds)")

plt.xticks(BENCHMARK_LENGTHS)
plt.grid(True)

plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# SECTION 7: 6.4 HALLUCINATION CHECK
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.4 Hallucination Check
</h2>

<p>
A language model may produce fluent and confident text that contains
incorrect or unsupported information. This behavior is commonly
described as hallucination.
</p>

<p>
GPT-2 is used to generate a short continuation for factual prompts.
The generated text should be reviewed against reliable reference
information. The model's output is not treated as verified fact.
</p>
"""))


# Load GPT-2 pretrained generation model
generation_tokenizer = AutoTokenizer.from_pretrained(
    GENERATION_MODEL_ID
)

generation_model = AutoModelForCausalLM.from_pretrained(
    GENERATION_MODEL_ID
)

generation_model.to(DEVICE)
generation_model.eval()


# GPT-2 has no separate padding token by default
generation_tokenizer.pad_token = (
    generation_tokenizer.eos_token
)

generation_model.config.pad_token_id = (
    generation_tokenizer.eos_token_id
)


# Factual prompts
factual_prompts = [

    "The capital city of France is",
    "The Earth revolves around",
    "Water freezes at",
    "The largest planet in our solar system is",
    "The human body has approximately"
]


hallucination_results = []

for prompt in factual_prompts:

    encoded_prompt = generation_tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        generated_ids = generation_model.generate(
            **encoded_prompt,
            max_new_tokens=30,
            do_sample=False,
            pad_token_id=generation_tokenizer.eos_token_id
        )

    generated_text = generation_tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    hallucination_results.append({

        "Prompt": prompt,
        "Generated Output": generated_text,
        "Human Evaluation": "Review Required",
        "Evaluation Notes": (
            "Compare generated claims with verified facts."
        )
    })


hallucination_df = pd.DataFrame(
    hallucination_results
)

display(
    hallucination_df.style.hide(axis="index")
)


display(HTML("""
<div style="
    background:#fff7ed;
    border-left:5px solid #ea580c;
    padding:18px;
    border-radius:8px;
    font-family:Arial,sans-serif;
">

    <h3 style="color:#9a3412;">
        Hallucination Analysis
    </h3>

    <p>
        Generated text must be checked against reliable references.
        Fluency does not guarantee factual accuracy.
    </p>

    <p>
        The table above contains model-generated continuations.
        The final Correct / Partly Correct / Wrong labels must be
        assigned after reviewing the actual outputs.
    </p>

</div>
"""))



# ---------------------------------------------------------------------
# SECTION 8: 6.5 BUILD THE MINI TEXT TOOLKIT
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.5 Build the Mini Text Toolkit
</h2>

<p>
The mini text toolkit combines pretrained sentiment analysis,
text summarization and tokenizer inspection into one reusable function.
</p>

<h3>Toolkit Features</h3>

<ul>
    <li>Sentiment label and confidence score.</li>
    <li>Short text summary.</li>
    <li>Token count.</li>
    <li>Truncation status.</li>
    <li>Handling for empty input.</li>
    <li>Handling for long input.</li>
</ul>
"""))


# Load pretrained T5 summarization model
summary_tokenizer = AutoTokenizer.from_pretrained(
    SUMMARIZATION_MODEL_ID
)

summary_model = AutoModelForSeq2SeqLM.from_pretrained(
    SUMMARIZATION_MODEL_ID
)

summary_model.to(DEVICE)
summary_model.eval()

print("Pretrained summarization model loaded successfully.")


# ---------------------------------------------------------------------
# MINI APPLICATION FUNCTION
# ---------------------------------------------------------------------

def text_toolkit(
    text,
    sentiment_max_length=512,
    summary_max_input_length=512,
    summary_max_output_length=60
):

    # Handle empty input
    if not isinstance(text, str) or not text.strip():

        return {

            "Sentiment": "Not Available",
            "Sentiment Score": 0.0,
            "Summary": "Please provide non-empty text.",
            "Token Count": 0,
            "Truncated": False,
            "Status": "Empty Input"
        }

  # Token count before truncation
     # Token count before truncation
    token_count = safe_token_count(
        text,
        sentiment_tokenizer
    )

    truncated = (
        token_count > sentiment_max_length
    )
    # Sentiment analysis
    sentiment_inputs = sentiment_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=sentiment_max_length
    ).to(DEVICE)

    with torch.inference_mode():

        sentiment_outputs = sentiment_model(
            **sentiment_inputs
        )

        sentiment_probabilities = torch.softmax(
            sentiment_outputs.logits,
            dim=-1
        )[0]

        sentiment_id = torch.argmax(
            sentiment_probabilities
        ).item()

        sentiment_score = sentiment_probabilities[
            sentiment_id
        ].item()

    sentiment_label = (
        sentiment_model.config.id2label[
            sentiment_id
        ]
    )

    # Text summarization
    summary_input_text = (
        "summarize: " + text
    )

    summary_inputs = summary_tokenizer(
        summary_input_text,
        return_tensors="pt",
        truncation=True,
        max_length=summary_max_input_length
    ).to(DEVICE)

    with torch.inference_mode():

        summary_outputs = summary_model.generate(
            **summary_inputs,
            max_new_tokens=summary_max_output_length,
            num_beams=4,
            early_stopping=True
        )

    summary_text = summary_tokenizer.decode(
        summary_outputs[0],
        skip_special_tokens=True
    )

    return {

        "Sentiment": sentiment_label,

        "Sentiment Score": round(
            sentiment_score,
            4
        ),

        "Summary": summary_text,
        "Token Count": token_count,
        "Truncated": truncated,
        "Status": "Processed Successfully"
    }



# ---------------------------------------------------------------------
# SECTION 9: MINI TOOLKIT APPLICATION DEMONSTRATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.5.1 Mini Toolkit Demonstration
</h2>

<p>
The toolkit is tested on different types of input text to verify
sentiment prediction, summarization, token counting and truncation
handling.
</p>
"""))


demo_texts = [

    """
    This movie was absolutely fantastic. The actors delivered
    outstanding performances, the screenplay was intelligent,
    and the direction was brilliant. I enjoyed every minute
    of the film and would definitely recommend it.
    """,

    """
    The film was disappointing. The story was predictable,
    the acting felt weak, and the movie was unnecessarily long.
    I would not recommend watching it.
    """,

    """
    Artificial intelligence is a field of computer science
    that focuses on developing systems capable of performing
    tasks that normally require human intelligence.
    """,

    ""
]


toolkit_results = []

for index, demo_text in enumerate(
    demo_texts,
    start=1
):

    result = text_toolkit(
        demo_text
    )

    toolkit_results.append({

        "Example": index,

        "Input Text": (
            demo_text.strip()
            if demo_text.strip()
            else "[EMPTY INPUT]"
        ),

        "Sentiment": result["Sentiment"],
        "Sentiment Score": result["Sentiment Score"],
        "Summary": result["Summary"],
        "Token Count": result["Token Count"],
        "Truncated": result["Truncated"],
        "Status": result["Status"]
    })


toolkit_df = pd.DataFrame(
    toolkit_results
)

display(
    toolkit_df.style.hide(axis="index")
)



# ---------------------------------------------------------------------
# SECTION 10: LONG INPUT HANDLING
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.5.2 Long Input Handling
</h2>

<p>
The toolkit is tested with a long input to verify that the tokenizer
detects whether the sentiment model's maximum sequence length
is exceeded.
</p>
"""))


long_text = (

    "This is a long text used to test Transformer truncation behavior. "
    "The input contains repeated sentences so that the token count "
    "exceeds the model's maximum sequence length. "

) * 150


long_input_result = text_toolkit(
    long_text,
    sentiment_max_length=128,
    summary_max_input_length=512
)


long_input_df = pd.DataFrame(
    list(long_input_result.items()),
    columns=["Toolkit Output", "Value"]
)

display(
    long_input_df.style.hide(axis="index")
)



# ---------------------------------------------------------------------
# SECTION 11: 6.6 REFLECTION — MARKDOWN
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.6 Reflection
</h2>

<div style="
    background:#eff6ff;
    border:1px solid #bfdbfe;
    padding:22px;
    border-radius:12px;
    font-family:Arial,sans-serif;
">

    <h3 style="color:#1e40af;">
        What I Understood
    </h3>

    <p>
        This practical demonstrated how pretrained Transformer models
        can be used for sentiment classification, text summarization
        and text generation without training a new model from scratch.
        Evaluation metrics provide a quantitative way to measure
        classification performance.
    </p>

    <h3 style="color:#1e40af;">
        What Remains Unclear
    </h3>

    <p>
        The internal reasoning of large language models, the causes
        of hallucinations, and the relationship between model size,
        context length and factual reliability require further study.
    </p>

    <h3 style="color:#1e40af;">
        One Real-World Model Disadvantage
    </h3>

    <p>
        Transformer models have computational costs that increase
        with sequence length. Long inputs require more memory and
        inference time. Truncation may also remove important context
        from a review or document.
    </p>

    <h3 style="color:#1e40af;">
        Suitable Model Family or Use Case
    </h3>

    <p>
        Smaller pretrained models such as DistilBERT can be suitable
        for sentiment classification when lower latency and reduced
        computational requirements are important. Encoder-decoder
        models such as T5 can be useful for text summarization and
        other text-to-text applications.
    </p>

</div>
"""))



# ---------------------------------------------------------------------
# SECTION 12: 6.7 NOTEBOOK QUALITY & ENVIRONMENT VERIFICATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.7 Notebook Quality and Environment Verification
</h2>

<p>
The notebook environment is inspected to document library versions,
execution device and reproducibility settings.
</p>

<p>
Before submission, the complete notebook should be restarted
and executed from top to bottom to confirm that all cells,
outputs and plots are reproducible.
</p>
"""))


environment_details = {

    "Python Version": platform.python_version(),

    "PyTorch Version": torch.__version__,

    "Transformers Version": __import__(
        "transformers"
    ).__version__,

    "Datasets Version": __import__(
        "datasets"
    ).__version__,

    "Hugging Face Hub Version": __import__(
        "huggingface_hub"
    ).__version__,

    "NumPy Version": np.__version__,

    "Pandas Version": pd.__version__,

    "Scikit-learn Version": __import__(
        "sklearn"
    ).__version__,

    "Device": str(DEVICE),

    "Random Seed": SEED,

    "Sentiment Model": SENTIMENT_MODEL_ID,

    "Summarization Model": SUMMARIZATION_MODEL_ID,

    "Generation Model": GENERATION_MODEL_ID
}


environment_df = pd.DataFrame(
    list(environment_details.items()),
    columns=["Environment Property", "Value"]
)

display(
    environment_df.style.hide(axis="index")
)



# ---------------------------------------------------------------------
# SECTION 13: RESULTS & ANALYSIS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
Results & Analysis
</h2>

<p>
The pretrained sentiment model was evaluated on 200 IMDB reviews.
Accuracy, precision, recall, F1-score and a confusion matrix were
generated to examine classification performance.
</p>

<p>
The truncation experiment compared four maximum sequence lengths.
The resulting metrics and inference times demonstrate how input
length can influence model behavior and computational cost.
</p>

<p>
The forward-pass benchmark measured inference time at multiple
sequence lengths. Results depend on hardware, library versions,
model implementation and runtime conditions.
</p>

<p>
The factual generation experiment produced short continuations
from GPT-2. These outputs must be checked against reliable sources
before assigning correctness labels.
</p>

<p>
The mini text toolkit combined pretrained sentiment analysis,
summarization and token inspection into a reusable function.
It was tested with positive, negative, informational, empty and
long text inputs.
</p>
"""))



# ---------------------------------------------------------------------
# SECTION 14: TASK 6 CONCLUSION & LEARNING OUTCOMES
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#064e3b,#047857);
    color:white;
    padding:28px;
    border-radius:15px;
    font-family:Arial,sans-serif;
    margin-top:25px;
">

    <h2 style="text-align:center;">
        TASK 6 COMPLETED SUCCESSFULLY
    </h2>

    <hr style="border:1px solid #6ee7b7;">

    <h3>Conclusion</h3>

    <p>
        This practical evaluated a pretrained Transformer sentiment
        classifier using 200 IMDB reviews. Classification metrics
        and a confusion matrix were generated to examine model
        performance.
    </p>

    <p>
        The effect of truncation was investigated using different
        maximum sequence lengths. Inference time was measured to
        examine computational cost as input length increased.
    </p>

    <p>
        Factual text generation was explored using GPT-2, highlighting
        the importance of checking generated information against
        reliable references. A mini text toolkit was developed to
        combine sentiment analysis, summarization, token counting
        and truncation detection.
    </p>

    <h3>Learning Outcomes</h3>

    <ul>
        <li>Evaluated a pretrained sentiment classification model.</li>
        <li>Calculated Accuracy, Precision, Recall and F1-score.</li>
        <li>Visualized classification performance using a Confusion Matrix.</li>
        <li>Investigated the effect of sequence truncation.</li>
        <li>Measured Transformer inference cost at different input lengths.</li>
        <li>Explored factual generation and hallucination risks.</li>
        <li>Developed a reusable mini text toolkit.</li>
        <li>Identified practical limitations of pretrained Transformer models.</li>
    </ul>

    <p style="text-align:center;color:#d1fae5;">
        Deep Learning Practical 6 | Task 6
    </p>

</div>
"""))


print("\n" + "=" * 75)
print("DEEP LEARNING PRACTICAL 6")
print("TASK 6: MINI APPLICATION & MODEL EVALUATION")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 75)


# ---------------------------------------------------------------------
# SECTION 15: FINAL EXPORT AND GENERATED FILE VERIFICATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.8 Final Export and Generated Files Verification
</h2>
<p>Export experiment results and verify the files that actually exist.</p>
"""))

OUTPUT_DIR = Path("task6_nlp_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Export the main figures if they were created earlier in the notebook/script.
# (The plots are also displayed inline during execution.)

pd.DataFrame({"review": review_texts, "actual_label": true_labels}).to_csv(OUTPUT_DIR / "imdb_200_reviews.csv", index=False)
pd.DataFrame({"actual_label": true_labels, "predicted_label": baseline_predictions, "correct_prediction": baseline_predictions == true_labels}).to_csv(OUTPUT_DIR / "baseline_sentiment_predictions.csv", index=False)
pd.DataFrame([baseline_metrics]).to_csv(OUTPUT_DIR / "baseline_evaluation_metrics.csv", index=False)
truncation_df.to_csv(OUTPUT_DIR / "sequence_length_comparison.csv", index=False)
truncation_count_df.to_csv(OUTPUT_DIR / "truncation_counts.csv", index=False)
benchmark_df.to_csv(OUTPUT_DIR / "inference_benchmark.csv", index=False)
hallucination_df.to_csv(OUTPUT_DIR / "gpt2_factual_generation_review.csv", index=False)
toolkit_df.to_csv(OUTPUT_DIR / "mini_toolkit_demo.csv", index=False)
long_input_df.to_csv(OUTPUT_DIR / "long_input_handling.csv", index=False)
environment_df.to_csv(OUTPUT_DIR / "environment_details.csv", index=False)

if "test_results_df" in globals():
    test_results_df.to_csv(OUTPUT_DIR / "input_handling_tests.csv", index=False)
    test_results_df.to_csv(OUTPUT_DIR / "edge_case_testing.csv", index=False)

generated_files = sorted(file.name for file in OUTPUT_DIR.iterdir() if file.is_file())
files_report_df = pd.DataFrame({"File Name": generated_files, "Status": ["Generated"] * len(generated_files)})
display(files_report_df)
print("\nOutput directory:", OUTPUT_DIR.resolve())
print("Total generated files:", len(generated_files))
for file_name in generated_files:
    print("✔", file_name)
print("\nTask 6 export verification completed.")
print("IMPORTANT: Review GPT-2 generated claims against reliable references and")
print("replace 'Review Required' with your own evidence-based evaluation before submission.")
print("Finally, restart the notebook kernel and run all cells from top to bottom.")



# ========================================================================
# NOTEBOOK CODE CELL 8
# ========================================================================



