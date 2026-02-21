import pandas as pd
import os
import pickle
from sklearn.ensemble import RandomForestRegressor

# --- Configuration ---
DATA_DIR = 'data/processed_data'
MODELS_DIR = 'models'

X_TRAIN_PATH = os.path.join(DATA_DIR, 'X_train_scaled.csv')
Y_TRAIN_PATH = os.path.join(DATA_DIR, 'y_train.csv')
PARAMS_PATH = os.path.join(MODELS_DIR, 'best_params.pkl')
MODEL_OUTPUT_PATH = os.path.join(MODELS_DIR, 'trained_model.pkl')

def train_and_save_model():
    # 1. Verify necessary files exist
    required_files = [X_TRAIN_PATH, Y_TRAIN_PATH, PARAMS_PATH]
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}. Please run previous scripts.")

    # 2. Load the training data
    print("Loading scaled training data...")
    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze() # Ensure y is a 1D Series

    # 3. Load the best parameters
    print(f"Loading best parameters from {PARAMS_PATH}...")
    with open(PARAMS_PATH, 'rb') as file:
        best_params = pickle.load(file)
    
    print(f"Parameters loaded: {best_params}")

    # 4. Initialize the model with the best parameters
    # The ** operator unpacks the dictionary so the keys become keyword arguments
    print("Initializing RandomForestRegressor with optimal parameters...")
    model = RandomForestRegressor(**best_params, random_state=42)

    # 5. Train the model
    print("Training the model... (This may take a moment)")
    model.fit(X_train, y_train)
    print("Model training complete!")

    # 6. Save the trained model
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print(f"Saving the trained model to {MODEL_OUTPUT_PATH}...")
    with open(MODEL_OUTPUT_PATH, 'wb') as file:
        pickle.dump(model, file)

    print("Success! The model is ready for evaluation or deployment.")

if __name__ == "__main__":
    train_and_save_model()