import pandas as pd

data = pd.read_csv("dataset/symptoms.csv")

# Get all symptom names (columns except target)
symptoms = list(data.columns)
symptoms.remove("diseases")

from flask import Flask, render_template, request
import pickle
import numpy as np

disease_info = {
    "Flu": "A viral infection causing fever, body pain, and fatigue.",
    "Common Cold": "A mild viral infection affecting nose and throat.",
    "GERD": "A digestive disorder affecting stomach acid flow.",
    "Allergy": "Reaction of immune system to foreign substances."
}

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html", symptoms=symptoms)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = [0]*len(symptoms)

        for symptom in request.form:
            index = symptoms.index(symptom)
            input_data[index] = 1

        input_data = np.array([input_data])

        prediction = model.predict(input_data)

        result = prediction[0]
        description = disease_info.get(result, "No description available")

        return render_template("index.html", result=result, description=description, symptoms=symptoms)

    except:
        return render_template("index.html", result="Error", symptoms=symptoms)
if __name__ == "__main__":
    app.run(debug=True)