from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load("model.pkl")

@app.route('/')
def home():
    return "API Running..."

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    df = pd.DataFrame([data])

    df['thickness'] = float(df['thickness'])
    df['value'] = float(df['value'])

    pred = model.predict(df)

    return jsonify({
        "speed": float(pred[0][0]),
        "plunge_rate": float(pred[0][1]),
        "dwell_time": float(pred[0][2])
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)