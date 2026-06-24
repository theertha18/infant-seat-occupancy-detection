# Import required libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import RFE
from skopt import BayesSearchCV  # For Bayesian Optimization
from sklearn.experimental import enable_halving_search_cv  # Enable experimental HalvingGridSearchCV
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV  # For Hyperband search

# ----------------------------
# Data Loading and Preprocessing
# ----------------------------

def load_preprocessed_data(filepath, allow_pickle=True):
    """Loads preprocessed data from a .npy file and returns a DataFrame."""
    data = np.load(filepath, allow_pickle=allow_pickle)
    columns = [f'feature_{i}' for i in range(data.shape[1] - 1)] + ['label']
    return pd.DataFrame(data, columns=columns)

# ----------------------------
# Evaluation and Visualization
# ----------------------------

def print_evaluation_metrics(y_test, y_pred, model_name):
    """Prints classification report and confusion matrix."""
    print(f"Classification Report for {model_name}:")
    print(classification_report(y_test, y_pred))
    print(f"Confusion Matrix for {model_name}:")
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
    plt.title(f"Confusion Matrix for {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

def plot_learning_curve(model, X, y, cv=5):
    """Plots learning curve to diagnose underfitting/overfitting."""
    train_sizes, train_scores, test_scores = learning_curve(model, X, y, cv=cv, n_jobs=-1,
                                                            train_sizes=np.linspace(0.1, 1.0, 5), random_state=42)
    train_mean, test_mean = np.mean(train_scores, axis=1), np.mean(test_scores, axis=1)
    train_std, test_std = np.std(train_scores, axis=1), np.std(test_scores, axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training Score")
    plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation Score")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="g")
    plt.title("Learning Curve")
    plt.xlabel("Training Set Size")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.show()

def evaluate_model_with_cross_validation(rf_model, X_train, y_train):
    """Performs cross-validation and prints average accuracy."""
    scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-Validation Accuracy Scores: {scores}")
    print(f"Mean Cross-Validation Accuracy: {np.mean(scores)}")

# ----------------------------
# Preprocessing and Feature Selection
# ----------------------------

def apply_smote(X_train, y_train):
    """Applies SMOTE to handle class imbalance."""
    smote = SMOTE(random_state=42)
    return smote.fit_resample(X_train, y_train)

def recursive_feature_elimination(X_train, y_train):
    """Performs RFE to select top 10 important features."""
    rf_model = RandomForestClassifier(random_state=42)
    selector = RFE(rf_model, n_features_to_select=10, step=1)
    selector = selector.fit(X_train, y_train)
    print(f"Selected Features: {selector.support_}")
    return selector

# ----------------------------
# Hyperparameter Tuning Methods
# ----------------------------

def tune_random_forest_with_grid_search(X_train, y_train):
    """Tunes Random Forest using Grid Search."""
    rf_model = RandomForestClassifier(random_state=42, class_weight='balanced')
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }
    search = GridSearchCV(rf_model, param_grid, cv=5, n_jobs=-1, verbose=2, scoring='accuracy')
    search.fit(X_train, y_train)
    print(f"Best parameters (Grid Search): {search.best_params_}")
    return search.best_estimator_

def tune_random_forest_with_random_search(X_train, y_train, n_iter=50):
    """Tunes Random Forest using Randomized Search."""
    rf_model = RandomForestClassifier(random_state=42, class_weight='balanced')
    param_dist = {
        'n_estimators': [50, 100, 200, 500],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False],
        'criterion': ['gini', 'entropy'],
        'max_features': ['auto', 'sqrt', 'log2']
    }
    search = RandomizedSearchCV(rf_model, param_distributions=param_dist, n_iter=n_iter,
                                cv=5, n_jobs=-1, verbose=2, random_state=42, scoring='accuracy')
    search.fit(X_train, y_train)
    print(f"Best parameters (Randomized Search): {search.best_params_}")
    return search.best_estimator_

def tune_random_forest_with_bayesian_optimization(X_train, y_train):
    """Tunes Random Forest using Bayesian Optimization."""
    rf_model = RandomForestClassifier(random_state=42, class_weight='balanced')
    param_dist = {
        'n_estimators': (50, 500),
        'max_depth': (10, 50),
        'min_samples_split': (2, 20),
        'min_samples_leaf': (1, 10),
        'bootstrap': [True, False],
        'criterion': ['gini', 'entropy']
    }
    bayes_search = BayesSearchCV(rf_model, param_dist, n_iter=32, cv=5, n_jobs=-1, random_state=42)
    bayes_search.fit(X_train, y_train)
    print(f"Best parameters (Bayesian Optimization): {bayes_search.best_params_}")
    return bayes_search.best_estimator_

def tune_random_forest_with_hyperband(X_train, y_train, search_type="grid"):
    """Tunes Random Forest using Hyperband strategy."""
    rf_model = RandomForestClassifier(random_state=42, class_weight='balanced')
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 15, 20],
        'min_samples_split': [10, 15, 20],
        'min_samples_leaf': [2, 4, 6],
        'bootstrap': [True],
        'criterion': ['gini', 'entropy'],
        'max_features': ['auto', 'sqrt', 'log2']
    }
    if search_type == "grid":
        search = HalvingGridSearchCV(rf_model, param_grid, cv=5, n_jobs=-1, verbose=2, scoring='accuracy')
    else:
        search = HalvingRandomSearchCV(rf_model, param_grid, cv=5, n_jobs=-1, verbose=2, scoring='accuracy')
    search.fit(X_train, y_train)
    print(f"Best parameters (Hyperband - {search_type.capitalize()} Search): {search.best_params_}")
    return search.best_estimator_

# ----------------------------
# Overfitting and Model Check
# ----------------------------

def check_overfitting_underfitting(rf_model, X_train, X_test, y_train, y_test):
    """Checks model fit by comparing training and test accuracy."""
    train_acc = rf_model.score(X_train, y_train)
    test_acc = rf_model.score(X_test, y_test)
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Testing Accuracy: {test_acc:.4f}")
    if train_acc > test_acc + 0.1:
        print("The model might be overfitting.")
    elif test_acc > train_acc + 0.1:
        print("The model might be underfitting.")
    else:
        print("The model is well-fitted.")

# ----------------------------
# Full Pipeline Execution
# ----------------------------

def train_and_evaluate_rf(filepath, search_method="grid", n_iter=50, search_type="grid"):
    """Main function to train, tune, evaluate and visualize Random Forest classifier."""
    features_df = load_preprocessed_data(filepath)
    X = features_df.drop(columns=['label'])
    y = features_df['label']

    # Encode labels
    y = LabelEncoder().fit_transform(y)

    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Handle class imbalance using SMOTE
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)

    # Tune hyperparameters using selected method
    if search_method == "grid":
        rf_model = tune_random_forest_with_grid_search(X_train_smote, y_train_smote)
    elif search_method == "random":
        rf_model = tune_random_forest_with_random_search(X_train_smote, y_train_smote, n_iter)
    elif search_method == "bayesian":
        rf_model = tune_random_forest_with_bayesian_optimization(X_train_smote, y_train_smote)
    elif search_method == "hyperband":
        rf_model = tune_random_forest_with_hyperband(X_train_smote, y_train_smote, search_type)
    else:
        raise ValueError("Invalid search_method. Must be one of ['grid', 'random', 'bayesian', 'hyperband']")

    # Evaluate model
    check_overfitting_underfitting(rf_model, X_train, X_test, y_train, y_test)
    y_pred = rf_model.predict(X_test)
    print_evaluation_metrics(y_test, y_pred, f"Tuned Random Forest ({search_method.capitalize()} Search)")
    plot_learning_curve(rf_model, X_train, y_train)
    evaluate_model_with_cross_validation(rf_model, X_train, y_train)

# ----------------------------
# Example Calls
# ----------------------------

# Train using Grid Search
train_and_evaluate_rf('/kaggle/input/individual-project-preprocessed-data/preprocessed_data.npy', search_method="grid")

# Train using Randomized Search
train_and_evaluate_rf('/kaggle/input/individual-project-preprocessed-data/preprocessed_data.npy', search_method="random", n_iter=50)

# Train using Bayesian Optimization
train_and_evaluate_rf('/kaggle/input/individual-project-preprocessed-data/preprocessed_data.npy', search_method="bayesian")

# Train using Hyperband - Grid
train_and_evaluate_rf('/kaggle/input/individual-project-preprocessed-data/preprocessed_data.npy', search_method="hyperband", search_type="grid")

# Train using Hyperband - Random
train_and_evaluate_rf('/kaggle/input/individual-project-preprocessed-data/preprocessed_data.npy', search_method="hyperband")
