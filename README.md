# Anticipation of Rainfall Using LSTM Deep Learning

A production-style time-series deep learning web application built with **TensorFlow/Keras** and **Streamlit** to forecast rainfall in Bengaluru using a **24-hour sliding window** across 18 meteorological features from `Bangalore.csv`.

## Overview

Instead of treating weather prediction as a single-row classification task, this project models temporal weather patterns sequentially using a stacked **Long Short-Term Memory (LSTM)** network. The app includes user authentication backed by **SQLite**, an interactive **24-hour prediction dashboard**, and an **Admin Exploratory Data Analysis (EDA) portal** powered by **Plotly**.

## Key Features

- **24-Hour Sequence Forecasting:** Ingests the last 24 hourly weather observations (18 features per step) to predict rain probability (`Rain Expected` vs. `No Rain`).
- **Dual Input Modes:** Run inference directly on the latest 24-hour sequence from `Bangalore.csv` or manually override the most recent hour's parameters to simulate scenarios.
- **Interactive Admin EDA:** Built-in `EDA.py` module featuring dataset previews, missing-value checks, univariate plots (Histogram, Boxplot, Countplot), bivariate plots (Scatter, Line, Bar), and multivariate visualizations (Pairplot & Correlation Heatmap).
- **User & Admin Authentication:** Secure SHA-256 hashed login/registration workflow stored in SQLite (`user_details.db`).

## Model Architecture

The model in `train_lstm.py` uses a chronological 80/20 train-test split, `MinMaxScaler` fitted strictly on the training set, and `EarlyStopping` to prevent overfitting:

- `LSTM(64, return_sequences=True)` → `Dropout(0.2)`
- `LSTM(32, return_sequences=False)` → `Dropout(0.2)`
- `Dense(16, activation="relu")`
- `Dense(1, activation="sigmoid")`
- **Optimizer:** Adam | **Loss:** Binary Cross-Entropy

## Evaluation Metrics (Test Set — 24,764 Sequences)

| Metric | Class `0` (No Rain) | Class `1` (Rain) | Overall |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.92 | 0.79 | — |
| **Recall** | 0.95 | 0.69 | — |
| **F1-Score** | 0.94 | **0.74** | — |
| **Accuracy** | — | — | **90%** |
| **ROC-AUC** | — | — | **0.9459** |

## Project Structure

```text
├── app.py                        # Streamlit web application & auth dashboard
├── train_lstm.py                 # 24-step LSTM sequence training script
├── EDA.py                        # Interactive Plotly EDA module (Admin view)
├── lstm_rainfall_model.keras     # Trained Keras LSTM model
├── lstm_scaler.pkl               # Fitted MinMaxScaler artifact
├── Bangalore.csv                 # Hourly Bengaluru weather dataset (18 features)
├── coverpage.png / s1.jpg        # App UI images
└── Images/                       # Admin sidebar graphics
