import pandas as pd
import os
from sklearn.model_selection import train_test_split

# --- Configuration ---
# Define file paths
INPUT_FILE_PATH = 'data/raw_data/raw.csv'
OUTPUT_DIR = 'data/processed_data'
TARGET_COLUMN = 'silica_concentrate'
DROP_COLUMNS = ['date']
TEST_SIZE = 0.2  # 20% for testing, 80% for training
RANDOM_STATE = 42 # For reproducibility

def split_and_save_data():
    # 1. Check if input file exists
    if not os.path.exists(INPUT_FILE_PATH):
        raise FileNotFoundError(f"The file {INPUT_FILE_PATH} was not found. Please ensure the data is downloaded and placed correctly.")

    print(f"Loading data from {INPUT_FILE_PATH}...")
    df = pd.read_csv(INPUT_FILE_PATH)

    # 2. Separate Features (X) and Target (y)
    # The prompt specifies the target is the last column, but using the name is safer.
    # We drop the target column to get features.
    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLUMNS)
    y = df[TARGET_COLUMN]

    print(f"Data shape: {df.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"Target: {y.name}")

    # 3. Split the data
    # Stratify is not strictly necessary for regression, but good practice if the distribution is skewed. 
    # Here we use a standard random split.
    print(f"Splitting data (Test size: {TEST_SIZE})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE
    )

    # 4. Save the datasets
    # Ensure the output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Saving processed datasets to {OUTPUT_DIR}...")
    
    X_train.to_csv(os.path.join(OUTPUT_DIR, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(OUTPUT_DIR, 'X_test.csv'), index=False)
    
    # Saving y series as dataframes with headers for consistency
    y_train.to_csv(os.path.join(OUTPUT_DIR, 'y_train.csv'), index=False, header=True)
    y_test.to_csv(os.path.join(OUTPUT_DIR, 'y_test.csv'), index=False, header=True)

    print("Success! The following files were created:")
    print(f"- {os.path.join(OUTPUT_DIR, 'X_train.csv')} ({X_train.shape})")
    print(f"- {os.path.join(OUTPUT_DIR, 'X_test.csv')} ({X_test.shape})")
    print(f"- {os.path.join(OUTPUT_DIR, 'y_train.csv')} ({y_train.shape})")
    print(f"- {os.path.join(OUTPUT_DIR, 'y_test.csv')} ({y_test.shape})")

if __name__ == "__main__":
    split_and_save_data()