from hashlib import sha256
import streamlit as st
import hashlib
import sqlite3
import numpy as np
import joblib
import os
import csv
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

st.subheader("ANTICIPATION OF RAINFALL USING MACHINE LEARNING")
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

# ✅ User Dashboard
if st.session_state.user_logged_in:
    st.sidebar.write(f"Welcome, {st.session_state.user_name}!")

    # Load **18-feature dummy model and scaler**
    model, scaler = joblib.load("model.pkl"), joblib.load("scaler.pkl")

    def make_prediction(input_data):
        input_array = np.array([list(input_data.values())]).astype(float)
        input_scaled = scaler.transform(input_array)
        prediction = model.predict(input_scaled)
        return "Rain Expected" if prediction[0] == 1 else "No Rain"

    st.title("Rain Prediction App")

    if 'predictions' not in st.session_state:
        st.session_state.predictions = []

    # 18 features
    input_data = {}
    params = [
        "temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
        "precipitation", "snowfall", "snow_depth", "pressure_msl", "surface_pressure",
        "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
        "wind_speed_10m", "wind_speed_100m", "wind_direction_10m", "wind_direction_100m", "wind_gusts_10m"
    ]

    default_values = {
        "temperature_2m": 20.0, "relative_humidity_2m": 85.0, "dew_point_2m": 17.0, "apparent_temperature": 21.0,
        "precipitation": 0.1, "snowfall": 0.0, "snow_depth": 0.0, "pressure_msl": 1010.0, "surface_pressure": 905.0,
        "cloud_cover": 80.0, "cloud_cover_low": 75.0, "cloud_cover_mid": 10.0, "cloud_cover_high": 5.0,
        "wind_speed_10m": 5.0, "wind_speed_100m": 10.0, "wind_direction_10m": 90.0, "wind_direction_100m": 92.0,
        "wind_gusts_10m": 15.0
    }

    for param in params:
        input_data[param] = st.number_input(param.replace("_", " ").capitalize(), value=default_values[param])

    if st.button("Predict Rain"):
        result = make_prediction(input_data)
        st.session_state.predictions.append(result)

        if result == "Rain Expected":
            st.markdown(f'<h2 style="color:red; font-size:36px;">{result}</h2>', unsafe_allow_html=True)
        else:
            st.markdown(f'<h2 style="color:green; font-size:36px;">{result}</h2>', unsafe_allow_html=True)

    if st.sidebar.button("Logout"):
        st.session_state.user_logged_in = False
        st.session_state.user_name = ""
        st.success("Logged out successfully!")
        st.rerun()

