import pandas as pd
import os
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

# --- Configuration ---
DATA_DIR = 'data/processed_data'
MODELS_DIR = 'models'
X_TRAIN_PATH = os.path.join(DATA_DIR, 'X_train_scaled.csv')
Y_TRAIN_PATH = os.path.join(DATA_DIR, 'y_train.csv')
OUTPUT_MODEL_PATH = os.path.join(MODELS_DIR, 'best_params.pkl')

def perform_grid_search():
    # 1. Verify data exists
    if not os.path.exists(X_TRAIN_PATH) or not os.path.exists(Y_TRAIN_PATH):
        raise FileNotFoundError("Training data not found. Please run the previous scripts.")

    print("Loading scaled training data...")
    X_train = pd.read_csv(X_TRAIN_PATH)
    # y_train was saved with a header, we need to extract it as a 1D array/Series
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze() 

    # 2. Define the Model and the Parameter Grid
    model = RandomForestRegressor(random_state=42)
    
    # These are standard starting parameters to test for a Random Forest
    param_grid = {
        'n_estimators': [50, 100, 200],       # Number of trees in the forest
        'max_depth': [None, 10, 20, 30],      # Maximum depth of the tree
        'min_samples_split': [2, 5, 10],      # Minimum number of samples required to split an internal node
    }

    # 3. Setup GridSearchCV
    # cv=5 means 5-fold cross-validation. n_jobs=-1 uses all available CPU cores.
    print(f"Initializing GridSearchCV with {cv_folds} folds...")
    grid_search = GridSearchCV(
        estimator=model, 
        param_grid=param_grid, 
        cv=5, 
        n_jobs=-1, 
        scoring='neg_mean_squared_error', # Standard metric for regression
        verbose=1
    )

    # 4. Execute the Grid Search
    print("Fitting the grid search... (This might take a moment)")
    grid_search.fit(X_train, y_train)

    # 5. Extract Best Parameters
    best_params = grid_search.best_params_
    print("\nGrid Search Complete!")
    print(f"Best Parameters Found: {best_params}")

    # 6. Save the Best Parameters
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print(f"Saving best parameters to {OUTPUT_MODEL_PATH}...")
    with open(OUTPUT_MODEL_PATH, 'wb') as file:
        pickle.dump(best_params, file)

    print("Success!")

if __name__ == "__main__":
    cv_folds = 5
    perform_grid_search()