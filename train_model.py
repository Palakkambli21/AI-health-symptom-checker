import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("dataset/symptoms.csv")

print("Columns:", data.columns)

# Separate input and output
X = data.drop("diseases", axis=1)
y = data["diseases"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained successfully!")