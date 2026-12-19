import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

FEATURES = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
    "precipitation", "snowfall", "snow_depth", "pressure_msl", "surface_pressure",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "wind_speed_10m", "wind_speed_100m", "wind_direction_10m", "wind_direction_100m", "wind_gusts_10m"
]
TIME_STEPS = 24

df = pd.read_csv("Bangalore.csv").dropna(subset=FEATURES).reset_index(drop=True)
target = (df["precipitation"] > 0.0).astype(int).values

split_idx = int(len(df) * 0.8)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(df[FEATURES].iloc[:split_idx].values)
X_test_scaled = scaler.transform(df[FEATURES].iloc[split_idx:].values)
y_train_raw, y_test_raw = target[:split_idx], target[split_idx:]

def create_sequences(X, y, time_steps=24):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i : i + time_steps])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

X_train, y_train = create_sequences(X_train_scaled, y_train_raw, TIME_STEPS)
X_test, y_test = create_sequences(X_test_scaled, y_test_raw, TIME_STEPS)

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(TIME_STEPS, len(FEATURES))),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

y_prob = model.predict(X_test).ravel()
y_pred = (y_prob >= 0.5).astype(int)
print(classification_report(y_test, y_pred))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

model.save("lstm_rainfall_model.keras")
joblib.dump(scaler, "lstm_scaler.pkl")
print("Saved lstm_rainfall_model.keras and lstm_scaler.pkl")

