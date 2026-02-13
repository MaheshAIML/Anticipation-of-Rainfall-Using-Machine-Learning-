# import numpy as np
# import tensorflow as tf
# import joblib
#
#
# def load_model():
#     model = tf.keras.models.load_model("rain_prediction_lstm.h5")
#     scaler = joblib.load("scaler.pkl")
#     return model, scaler
#
#
# def make_prediction(input_data):
#     model, scaler = load_model()
#
#     # Convert input dictionary to numpy array
#     input_array = np.array([list(input_data.values())]).astype(float)
#
#     # Normalize input data
#     input_scaled = scaler.transform(input_array)
#
#     # Reshape for LSTM model
#     input_reshaped = input_scaled.reshape((1, 1, input_scaled.shape[1]))
#
#     # Make prediction
#     prediction = model.predict(input_reshaped)
#
#     return "Rain Expected" if prediction[0][0] > 0.5 else "No Rain"
#
#
# if __name__ == "__main__":
#     # Example test cases
#     examples = [
#         {
#             "temperature_2m": 20.0,
#             "relative_humidity_2m": 85.0,
#             "dew_point_2m": 17.0,
#             "apparent_temperature": 21.0,
#             "precipitation": 0.1,
#             "snowfall": 0.0,
#             "snow_depth": 0.0,
#             "pressure_msl": 1010.0,
#             "surface_pressure": 905.0,
#             "cloud_cover": 80.0,
#             "cloud_cover_low": 75.0,
#             "cloud_cover_mid": 10.0,
#             "cloud_cover_high": 5.0,
#             "wind_speed_10m": 5.0,
#             "wind_speed_100m": 10.0,
#             "wind_direction_10m": 90.0,
#             "wind_direction_100m": 92.0,
#             "wind_gusts_10m": 15.0
#         },
#         {
#             "temperature_2m": 30.0,
#             "relative_humidity_2m": 60.0,
#             "dew_point_2m": 20.0,
#             "apparent_temperature": 32.0,
#             "precipitation": 0.0,
#             "snowfall": 0.0,
#             "snow_depth": 0.0,
#             "pressure_msl": 1015.0,
#             "surface_pressure": 910.0,
#             "cloud_cover": 20.0,
#             "cloud_cover_low": 10.0,
#             "cloud_cover_mid": 5.0,
#             "cloud_cover_high": 5.0,
#             "wind_speed_10m": 2.0,
#             "wind_speed_100m": 5.0,
#             "wind_direction_10m": 70.0,
#             "wind_direction_100m": 75.0,
#             "wind_gusts_10m": 8.0
#         },
#         {
#             "temperature_2m": 15.0,
#             "relative_humidity_2m": 95.0,
#             "dew_point_2m": 14.0,
#             "apparent_temperature": 16.0,
#             "precipitation": 5.0,
#             "snowfall": 0.0,
#             "snow_depth": 0.0,
#             "pressure_msl": 1008.0,
#             "surface_pressure": 902.0,
#             "cloud_cover": 90.0,
#             "cloud_cover_low": 85.0,
#             "cloud_cover_mid": 50.0,
#             "cloud_cover_high": 30.0,
#             "wind_speed_10m": 10.0,
#             "wind_speed_100m": 15.0,
#             "wind_direction_10m": 110.0,
#             "wind_direction_100m": 115.0,
#             "wind_gusts_10m": 20.0
#         }
#     ]
#
#     for i, example in enumerate(examples):
#         print(f"Example {i + 1}: {make_prediction(example)}")

import numpy as np
import tensorflow as tf
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


def load_model():
    model = tf.keras.models.load_model("rain_prediction_lstm.h5")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


def make_prediction(input_data):
    model, scaler = load_model()

    # Convert input dictionary to numpy array
    input_array = np.array([list(input_data.values())]).astype(float)

    # Normalize input data
    input_scaled = scaler.transform(input_array)

    # Reshape for LSTM model
    input_reshaped = input_scaled.reshape((1, 1, input_scaled.shape[1]))

    # Make prediction
    prediction = model.predict(input_reshaped)

    return "Rain Expected" if prediction[0][0] > 0.5 else "No Rain"


if __name__ == "__main__":
    # Load dataset
    file_path = "Bangalore.csv"
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df.drop(columns=['Unnamed: 0'], inplace=True)
    df['rain_label'] = (df['rain'] > 0).astype(int)
    df.drop(columns=['rain'], inplace=True)

    # Select features (excluding date and label)
    features = df.drop(columns=['date', 'rain_label'])
    target = df['rain_label']

    # Split dataset (20% test data)
    _, X_test, _, y_test = train_test_split(features, target, test_size=0.003, random_state=42, stratify=target)

    # Convert test data into prediction format
    X_test['Prediction'] = X_test.apply(lambda row: make_prediction(row.to_dict()), axis=1)

    # Save predictions to CSV
    X_test.to_csv("predicted_rain_data.csv", index=False)

    # Display the dataframe with predictions
    print(X_test.head())