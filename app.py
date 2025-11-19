from flask import Flask, render_template, request, jsonify
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

app = Flask(__name__)

# File paths
MODELS_DIR = 'models'
DATA_DIR = 'data'
os.makedirs(MODELS_DIR, exist_ok=True)

WHITE_MODEL = os.path.join(MODELS_DIR, 'rf_model_white.pkl')
RED_MODEL = os.path.join(MODELS_DIR, 'rf_model_red.pkl')

WHITE_CSV = os.path.join(DATA_DIR, 'winequality-white.csv')
RED_CSV = os.path.join(DATA_DIR, 'winequality-red.csv')

FEATURE_ORDER = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides',
    'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol'
]


# ---------------------------
# Utility: Train a model if missing
# ---------------------------
def train_and_save(csv_path, model_path):
    print(f"⚙️ Training model for: {csv_path}")

    df = pd.read_csv(csv_path, sep=';') if ';' in open(csv_path).readline() else pd.read_csv(csv_path)
    df = df.dropna()
    X = df.drop('quality', axis=1)
    y = df['quality']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1))
    ])

    pipe.fit(X_train, y_train)
    joblib.dump(pipe, model_path)

    preds = pipe.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"✅ Model saved at {model_path} | MSE: {mse:.3f} | R²: {r2:.3f}")
    return pipe


# ---------------------------
# Load or Train models
# ---------------------------
models = {}

# White wine
if os.path.exists(WHITE_MODEL):
    models['white'] = joblib.load(WHITE_MODEL)
    print("✅ White wine model loaded.")
else:
    print("⚠️ White wine model not found. Training now...")
    models['white'] = train_and_save(WHITE_CSV, WHITE_MODEL)

# Red wine
if os.path.exists(RED_MODEL):
    models['red'] = joblib.load(RED_MODEL)
    print("✅ Red wine model loaded.")
else:
    print("⚠️ Red wine model not found. Training now...")
    models['red'] = train_and_save(RED_CSV, RED_MODEL)


# ---------------------------
# Routes
# ---------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    wine_type = data.get('wine_type', 'white').lower()

    features = [float(data.get(f, 0)) for f in FEATURE_ORDER]
    model = models.get(wine_type)

    if model is None:
        return jsonify({'error': f'Model for {wine_type} wine not available.'}), 400

    pred = model.predict([features])[0]
    return jsonify({'prediction': round(float(pred), 2)})


@app.route('/chart-data/<wine>')
def chart_data(wine):
    csv_path = os.path.join(DATA_DIR, 'winequality-white.csv' if wine == 'white' else 'winequality-red.csv')
    if not os.path.exists(csv_path):
        return jsonify({'error': 'CSV missing on server.'}), 400

    df = pd.read_csv(csv_path, sep=';') if ';' in open(csv_path).readline() else pd.read_csv(csv_path)
    counts = df['quality'].value_counts().sort_index()
    return jsonify({'labels': counts.index.tolist(), 'values': counts.values.tolist()})


# ---------------------------
# Run
# ---------------------------
if __name__ == '__main__':
    print("🚀 Starting Flask Wine Quality Predictor...")
    app.run(debug=True)
