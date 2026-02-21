import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
# Define file paths based on the output of the previous script
DATA_DIR = 'data/processed_data'
X_TRAIN_PATH = os.path.join(DATA_DIR, 'X_train.csv')
X_TEST_PATH = os.path.join(DATA_DIR, 'X_test.csv')

def normalize_data():
    # 1. Verify that the necessary files exist
    if not os.path.exists(X_TRAIN_PATH) or not os.path.exists(X_TEST_PATH):
        raise FileNotFoundError(
            "Training or testing data not found. Please run the data splitting script first."
        )

    print("Loading training and testing features...")
    X_train = pd.read_csv(X_TRAIN_PATH)
    X_test = pd.read_csv(X_TEST_PATH)

    # 2. Initialize the Scaler
    scaler = StandardScaler()

    # 3. Fit and Transform the Training Data
    # CRITICAL: We only FIT the scaler on the training data to prevent data leakage.
    print("Fitting the scaler to X_train and transforming...")
    X_train_scaled_array = scaler.fit_transform(X_train)
    
    # 4. Transform the Testing Data
    # We use the parameters (mean and variance) learned from the training data 
    # to scale the testing data.
    print("Transforming X_test...")
    X_test_scaled_array = scaler.transform(X_test)

    # 5. Convert back to DataFrames
    # Scikit-learn outputs NumPy arrays. Converting them back to DataFrames 
    # allows us to preserve the column headers for future steps.
    X_train_scaled = pd.DataFrame(X_train_scaled_array, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled_array, columns=X_test.columns)

    # 6. Save the scaled datasets
    print(f"Saving scaled datasets to {DATA_DIR}...")
    
    train_output_path = os.path.join(DATA_DIR, 'X_train_scaled.csv')
    test_output_path = os.path.join(DATA_DIR, 'X_test_scaled.csv')
    
    X_train_scaled.to_csv(train_output_path, index=False)
    X_test_scaled.to_csv(test_output_path, index=False)

    print("Success! The following files were created:")
    print(f"- {train_output_path}")
    print(f"- {test_output_path}")

if __name__ == "__main__":
    normalize_data()