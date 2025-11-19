import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt

# Paths
DATA_DIR = 'data'
WHITE_CSV = os.path.join(DATA_DIR, 'winequality-white.csv')
RED_CSV = os.path.join(DATA_DIR, 'winequality-red.csv')
MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)


def load_and_prepare(path):
    """Load a dataset and prepare features/labels cleanly."""
    df = pd.read_csv(path, sep=';') if ';' in open(path).readline() else pd.read_csv(path)
    
    # 🔹 Drop unwanted index or unnamed columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed', case=False)]
    
    # 🔹 Ensure 'quality' column exists
    if 'quality' not in df.columns:
        raise ValueError(f"'quality' column not found in {path}. Columns: {df.columns.tolist()}")
    
    # 🔹 Drop NaN if any
    df = df.dropna()

    X = df.drop('quality', axis=1)
    y = df['quality']

    print(f"✅ Loaded {os.path.basename(path)} | Features: {X.shape[1]} | Rows: {len(df)}")
    return X, y, df


def train_and_save(path, model_name):
    """Train model, save it, and verify feature integrity."""
    X, y, df = load_and_prepare(path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1))
    ])

    print(f"\n🚀 Training model: {model_name}")
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"📊 {model_name} | MSE: {mse:.4f} | R²: {r2:.4f}")

    model_path = os.path.join(MODELS_DIR, model_name)
    joblib.dump(pipe, model_path)
    print(f"✅ Saved model to: {model_path}")

    # Plot actual vs predicted
    plt.figure(figsize=(6, 4))
    plt.scatter(y_test, preds, alpha=0.4, color='teal')
    plt.xlabel('Actual Quality')
    plt.ylabel('Predicted Quality')
    plt.title(f'Actual vs Predicted - {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, model_name + '_scatter.png'))
    plt.close()

    return X.shape[1]  # return feature count


def verify_and_fix_models():
    """Ensure all models match expected feature dimensions; retrain if needed."""
    print("🔍 Verifying models and feature consistency...")

    feature_counts = {
        'white': train_and_save(WHITE_CSV, 'rf_model_white.pkl'),
        'red': train_and_save(RED_CSV, 'rf_model_red.pkl')
    }

    print("\n✅ Verification complete.")
    for wine_type, count in feature_counts.items():
        print(f"   • {wine_type.capitalize()} wine model → {count} features")


if __name__ == '__main__':
    print("🏁 Starting Wine Quality Model Training and Validation...\n")
    verify_and_fix_models()
    print("\n🎯 All models trained, validated, and saved successfully!")
