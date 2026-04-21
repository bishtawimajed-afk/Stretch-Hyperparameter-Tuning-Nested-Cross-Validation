import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)
    
    # Drop unique identifiers if they exist
    if 'customer_id' in df.columns:
        df = df.drop('customer_id', axis=1)
        
    # The target column in your file is 'churned'
    target_col = 'churned'
    
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found. Available columns: {df.columns.tolist()}")

    # Separate features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Automatically convert categorical variables to dummy/indicator variables
    X = pd.get_dummies(X, drop_first=True)
    
    return X, y

def run_grid_search(X, y):
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X, y)
    return grid_search

def plot_results(grid_search):
    results_df = pd.DataFrame(grid_search.cv_results_)
    best_mss = grid_search.best_params_['min_samples_split']
    
    # Filter for the best min_samples_split to visualize depth vs estimators
    subset = results_df[results_df['param_min_samples_split'] == best_mss].copy()
    
    # Convert 'None' in max_depth to a string for plotting
    subset['param_max_depth'] = subset['param_max_depth'].fillna('None')
    
    pivot = subset.pivot(index='param_max_depth', columns='param_n_estimators', values='mean_test_score')
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, annot=True, cmap='viridis', fmt=".4f", cbar_kws={'label': 'F1 Score'})
    plt.title(f'Random Forest Optimization (min_samples_split={best_mss})')
    plt.xlabel('Number of Estimators')
    plt.ylabel('Maximum Depth')
    plt.tight_layout()
    plt.savefig('rf_optimization_heatmap.png', dpi=300)

if __name__ == "__main__":
    # Ensure the file name matches your folder
    data_path = 'telecom_churn.csv'
    
    X, y = load_and_preprocess(data_path)
    
    print("Starting Grid Search...")
    search_results = run_grid_search(X, y)
    
    print("\n" + "="*40)
    print(f"Best Configuration: {search_results.best_params_}")
    print(f"Optimized F1 Score: {search_results.best_score_:.4f}")
    print("="*40 + "\n")
    
    plot_results(search_results)
    print("Heatmap saved as 'rf_optimization_heatmap.png'")