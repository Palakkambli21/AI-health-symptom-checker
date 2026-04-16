import pandas as pd

# Load dataset
data = pd.read_csv("dataset/symptoms.csv")

print("Original shape:", data.shape)

# Reduce dataset (3000 rows, 50 columns)
data = data.iloc[:3000, :50]

print("Reduced shape:", data.shape)

# Save reduced dataset
data.to_csv("dataset/symptoms.csv", index=False)

print("Dataset reduced successfully!")