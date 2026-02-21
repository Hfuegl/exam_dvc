import pandas as pd
import os
import pickle
import json
from sklearn.metrics import mean_squared_error, r2_score

# --- Configuration ---
DATA_DIR = 'data'
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed_data')
MODELS_DIR = 'models'
METRICS_DIR = 'metrics'

# Input files
X_TEST_PATH = os.path.join(PROCESSED_DIR, 'X_test_scaled.csv')
Y_TEST_PATH = os.path.join(PROCESSED_DIR, 'y_test.csv')
MODEL_PATH = os.path.join(MODELS_DIR, 'trained_model.pkl')

# Output files
PREDICTIONS_PATH = os.path.join(DATA_DIR, 'predictions.csv')
SCORES_PATH = os.path.join(METRICS_DIR, 'scores.json')

def evaluate_model():
    # 1. Verify necessary files exist
    required_files = [X_TEST_PATH, Y_TEST_PATH, MODEL_PATH]
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}. Please run previous scripts.")

    # 2. Load the test data and the model
    print("Loading test data and trained model...")
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze()
    
    with open(MODEL_PATH, 'rb') as file:
        model = pickle.load(file)

    # 3. Generate Predictions
    print("Generating predictions on the test set...")
    predictions = model.predict(X_test)

    # 4. Save Predictions to data directory
    # We save the actual vs predicted values side-by-side for easy manual inspection
    predictions_df = pd.DataFrame({
        'actual_silica_concentrate': y_test,
        'predicted_silica_concentrate': predictions
    })
    
    print(f"Saving predictions to {PREDICTIONS_PATH}...")
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    # 5. Calculate Evaluation Metrics
    print("Calculating evaluation metrics...")
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    scores = {
        "mean_squared_error": mse,
        "r_squared": r2
    }
    
    print(f"\nModel Performance:")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}\n")

    # 6. Save Metrics to JSON
    os.makedirs(METRICS_DIR, exist_ok=True)
    
    print(f"Saving metrics to {SCORES_PATH}...")
    with open(SCORES_PATH, 'w') as file:
        json.dump(scores, file, indent=4)

    print("Evaluation Complete! All files have been successfully saved.")

if __name__ == "__main__":
    evaluate_model()