import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

def load_data(filepath):
    """Loads data and performs automated preprocessing."""
    df = pd.read_csv(filepath)
    
    # Drop unique identifiers
    if 'customer_id' in df.columns:
        df = df.drop('customer_id', axis=1)
        
    # Define target and features based on your specific file columns
    target_col = 'churned'
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Convert categorical variables to dummies
    X = pd.get_dummies(X, drop_first=True)
    return X, y

def run_nested_comparison():
    data_path = 'telecom_churn.csv'
    X, y = load_data(data_path)
    
    # Define CV strategies
    # Outer CV: For unbiased error estimation
    # Inner CV: For hyperparameter tuning
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Define grids for both models
    rf_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    
    dt_grid = {
        'max_depth': [3, 5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }

    models = {
        'Random Forest': (RandomForestClassifier(class_weight='balanced', random_state=42), rf_grid),
        'Decision Tree': (DecisionTreeClassifier(class_weight='balanced', random_state=42), dt_grid)
    }

    results = []

    print("Starting Nested Cross-Validation...")
    print("This process evaluates the 'Honest' performance of each model configuration.")

    for name, (model, grid) in models.items():
        print(f"Processing {name}...")
        
        # 1. Inner Loop: GridSearchCV to find best params
        clf = GridSearchCV(estimator=model, param_grid=grid, cv=inner_cv, scoring='f1', n_jobs=-1)
        
        # 2. Outer Loop: cross_val_score to get the unbiased (Honest) score
        nested_scores = cross_val_score(clf, X, y, cv=outer_cv, scoring='f1', n_jobs=-1)
        
        # 3. Optimistic Score: Fit on full data to see the "Best" score from GridSearch
        clf.fit(X, y)
        inner_score = clf.best_score_
        outer_score = nested_scores.mean()
        
        results.append({
            'Model': name,
            'Inner (Optimistic)': round(inner_score, 4),
            'Outer (Honest)': round(outer_score, 4),
            'Gap': round(inner_score - outer_score, 4)
        })

    # Output the comparison table
    results_df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("FINAL NESTED CV COMPARISON TABLE")
    print("="*60)
    print(results_df.to_string(index=False))
    print("="*60)

if __name__ == "__main__":
    run_nested_comparison()