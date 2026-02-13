import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
import joblib

# Create dummy data with 18 features
X_dummy = np.random.rand(100, 18)
y_dummy = np.random.randint(0, 2, size=(100,))

# Fit and save scaler
scaler = StandardScaler().fit(X_dummy)
joblib.dump(scaler, "scaler.pkl")

# Fit and save dummy model
model = DummyClassifier(strategy="most_frequent").fit(X_dummy, y_dummy)
joblib.dump(model, "model.pkl")

print("Dummy model and scaler created successfully!")