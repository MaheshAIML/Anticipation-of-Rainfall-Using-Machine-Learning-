import streamlit as st
import hashlib
import sqlite3
import numpy as np
import pandas as pd
import joblib
import os
import csv
from tensorflow.keras.models import load_model
from EDA import ExploratoryDataAnalysis

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {"#deb090"};
    }}
    </style>
    """,
    unsafe_allow_html=True
)

st.subheader("ANTICIPATION OF RAINFALL USING LSTM DEEP LEARNING")
st.image("coverpage.png")
st.sidebar.image("s1.jpg")

# Problem & website description (unchanged)
problem_description = """..."""  # keep as in your original code
website_description = """..."""  # keep as in your original code

st.sidebar.markdown(problem_description)
st.markdown(website_description)

# SQLite user management functions (unchanged)
def create_connection():
    return sqlite3.connect('user_details.db')

def create_user_table():
    conn = create_connection()
    conn.execute('''CREATE TABLE IF NOT EXISTS users
                    (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    country TEXT,
                    state TEXT,
                    password TEXT,
                    phone TEXT,
                    email TEXT);''')
    conn.commit()
    conn.close()

create_user_table()

# Admin credentials
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = hashlib.sha256("admin123".encode()).hexdigest()

# Initialize session state
if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False
if "user_logged_in" not in st.session_state:
    st.session_state.user_logged_in = False
if "user_name" not in st.session_state:
    st.session_state.user_name = ""

# Sidebar auth
option = st.sidebar.selectbox("Select an option", ["Login", "Register", "Admin Login"])

if option == "Admin Login":
    st.sidebar.subheader("Admin Login")
    username = st.sidebar.text_input("Admin Username")
    password = st.sidebar.text_input("Admin Password", type="password")

    if st.sidebar.button("Login"):
        if username == ADMIN_USERNAME and hashlib.sha256(password.encode()).hexdigest() == ADMIN_PASSWORD:
            st.session_state.admin_logged_in = True
            st.success("Admin Login Successful!")
            st.rerun()

    if st.session_state.admin_logged_in:
        st.sidebar.success("Admin Logged In")
        data_paths = {"Dataset 1": "Bangalore.csv", "Dataset 2": "users.csv"}
        eda = ExploratoryDataAnalysis(data_paths)
        eda.run()
        if st.sidebar.button("Logout"):
            st.session_state.admin_logged_in = False
            st.success("Logged out successfully!")
            st.rerun()

elif option == "Register":
    st.subheader("Register User")
    name = st.sidebar.text_input("Name")
    country = st.sidebar.text_input("Country")
    state = st.sidebar.text_input("State")
    password = st.sidebar.text_input("Password", type="password")
    phone = st.sidebar.text_input("Phone")
    email = st.sidebar.text_input("Email")

    if st.sidebar.button("Register"):
        conn = create_connection()
        hashed_password = hashlib.sha256(password.encode()).hexdigest()
        conn.execute('''INSERT INTO users (name, country, state, password, phone, email)
                        VALUES (?, ?, ?, ?, ?, ?)''', (name, country, state, hashed_password, phone, email))
        conn.commit()
        conn.close()

        csv_file = "users.csv"
        with open(csv_file, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if os.stat(csv_file).st_size == 0:
                writer.writerow(["Name", "Country", "State", "Password", "Phone", "Email"])
            writer.writerow([name, country, state, hashed_password, phone, email])

        st.sidebar.success("Registration Successful! Please login.")
        st.rerun()

elif option == "Login":
    st.sidebar.subheader("User Login")
    email = st.sidebar.text_input("Email")
    password = st.sidebar.text_input("Password", type="password")

    if st.sidebar.button("Login"):
        conn = create_connection()
        cursor = conn.cursor()
        hashed_password = hashlib.sha256(password.encode()).hexdigest()
        cursor.execute('''SELECT * FROM users WHERE email=? AND password=?''', (email, hashed_password))
        user = cursor.fetchone()
        conn.close()
        if user:
            st.session_state.user_logged_in = True
            st.session_state.user_name = user[1]
            st.success(f"Welcome {st.session_state.user_name}!")
            st.rerun()
        else:
            st.error("Invalid user credentials")

# ✅ User Dashboard (LSTM Time-Series)
if st.session_state.user_logged_in:
    st.sidebar.write(f"Welcome, {st.session_state.user_name}!")

    TIME_STEPS = 24
    params = [
        "temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
        "precipitation", "snowfall", "snow_depth", "pressure_msl", "surface_pressure",
        "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
        "wind_speed_10m", "wind_speed_100m", "wind_direction_10m", "wind_direction_100m", "wind_gusts_10m"
    ]

    @st.cache_resource
    def load_lstm_artifacts():
        model = load_model("lstm_rainfall_model.keras")
        scaler = joblib.load("lstm_scaler.pkl")
        return model, scaler

    @st.cache_data
    def load_history():
        return pd.read_csv("Bangalore.csv").dropna(subset=params)

    try:
        model, scaler = load_lstm_artifacts()
        history_df = load_history()
    except Exception as e:
        st.error(f"Could not load LSTM model or scaler. Error: {e}")
        st.stop()

    def make_prediction(sequence_df):
        scaled = scaler.transform(sequence_df[params].values.astype(float))
        X_input = scaled.reshape(1, TIME_STEPS, len(params))
        prob = float(model.predict(X_input, verbose=0)[0][0])
        label = "Rain Expected" if prob >= 0.5 else "No Rain"
        return label, prob

    st.title("LSTM Time-Series Rain Prediction App")

    if 'predictions' not in st.session_state:
        st.session_state.predictions = []

    mode = st.radio(
        "Choose Input Mode",
        ["Latest 24-hour sequence from Bangalore.csv", "Override most recent hour manually"]
    )

    if mode == "Latest 24-hour sequence from Bangalore.csv":
        window_df = history_df[params].tail(TIME_STEPS).copy()
        st.dataframe(window_df.tail(5))
    else:
        base_window = history_df[params].tail(TIME_STEPS - 1).copy()
        defaults = history_df[params].iloc[-1].to_dict()
        manual_row = {
            param: st.number_input(
                param.replace("_", " ").capitalize(),
                value=float(defaults[param])
            )
            for param in params
        }
        window_df = pd.concat([base_window, pd.DataFrame([manual_row])], ignore_index=True)

    if st.button("Predict Rain"):
        try:
            result, prob = make_prediction(window_df)
            st.session_state.predictions.append((result, prob))
            color = "red" if result == "Rain Expected" else "green"
            st.markdown(
                f'<h2 style="color:{color}; font-size:36px;">{result} ({prob*100:.1f}%)</h2>',
                unsafe_allow_html=True
            )
            st.progress(prob)
        except Exception as e:
            st.error(f"Prediction shape/input error: {e}")

    if st.sidebar.button("Logout"):
        st.session_state.user_logged_in = False
        st.session_state.user_name = ""
        st.success("Logged out successfully!")
        st.rerun()



