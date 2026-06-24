import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.stats import randint

def load_preprocessed_data(filepath, allow_pickle=True):
    """
    Loads preprocessed features from .npy and converts to a DataFrame.

    Parameters:
        filepath (str): Path to the saved .npy file
        allow_pickle (bool): Required for numpy arrays saved with pickling

    Returns:
        DataFrame: Contains extracted features and labels
    """
    # Load numpy array data from file
    data = np.load(filepath, allow_pickle=allow_pickle)
    # Generate column names for features and one for label
    columns = [f'feature_{i}' for i in range(data.shape[1] - 1)] + ['label']
    # Convert to pandas DataFrame for easier manipulation
    features_df = pd.DataFrame(data, columns=columns)
    return features_df

def print_evaluation_metrics(y_test, y_pred, model_name):
    """
    Displays classification metrics and confusion matrix.

    Parameters:
        y_test: True labels
        y_pred: Predicted labels
        model_name (str): Title for display
    """
    # Print classification report (precision, recall, f1-score, support)
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred))

    # Compute confusion matrix and plot heatmap
    print(f"\nConfusion Matrix for {model_name}:")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
    plt.title(f"Confusion Matrix for {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

def train_knn_with_randomized_search(X_train, X_test, y_train, y_test):
    """
    Performs hyperparameter tuning using RandomizedSearchCV on KNN.

    Parameters:
        X_train, X_test: Scaled features
        y_train, y_test: Encoded labels

    Returns:
        best_knn_model: Best estimator from Randomized Search
    """
    # Define hyperparameter search space
    param_dist = {
        'n_neighbors': randint(1, 30),  # Number of neighbors from 1 to 30
        'weights': ['uniform', 'distance'],  # Weight function used in prediction
        'metric': ['euclidean', 'manhattan', 'chebyshev', 'minkowski']  # Distance metrics to consider
    }

    # Initialize basic KNN classifier
    knn_model = KNeighborsClassifier()
    # Setup randomized search with 50 iterations, 5-fold CV, parallel jobs
    random_search = RandomizedSearchCV(
        knn_model,
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    # Fit RandomizedSearchCV on training data to find best hyperparameters
    random_search.fit(X_train, y_train)

    # Extract best model found by randomized search
    best_knn_model = random_search.best_estimator_
    print(f"\nBest Hyperparameters for KNN: {random_search.best_params_}")

    # Predict on test set using the best model
    y_pred = best_knn_model.predict(X_test)
    # Display performance metrics and confusion matrix
    print_evaluation_metrics(y_test, y_pred, "K-Nearest Neighbors (Randomized Search Tuned)")

    return best_knn_model

def train_and_evaluate_knn(filepath, save_model=True, save_dir='./'):
    """
    Full pipeline to train, evaluate, and optionally save KNN model and scaler.

    Parameters:
        filepath (str): Path to .npy file
        save_model (bool): Whether to persist the model
        save_dir (str): Folder to save .pkl model/scaler files

    Returns:
        knn_model, scaler: Trained KNN model and StandardScaler
    """
    # Load features and labels from preprocessed data file
    features_df = load_preprocessed_data(filepath)
    # Separate features from label
    X = features_df.drop(columns=['label'])
    y = features_df['label']

    # Encode categorical labels as integers for model compatibility
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Calculate a stratified test size proportion based on class distribution
    test_size_proportion = max(len(np.unique(y_encoded)) / len(y_encoded) + 0.05, 0.2)
    test_size_proportion = min(test_size_proportion, 0.5)  # Cap at 50% max

    # Perform stratified train/test split to preserve class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=test_size_proportion,
        random_state=42,
        stratify=y_encoded
    )

    # Scale features to zero mean and unit variance (important for KNN distance metrics)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train KNN with randomized hyperparameter search and evaluate performance
    knn_model = train_knn_with_randomized_search(X_train_scaled, X_test_scaled, y_train, y_test)

    # Save trained KNN model and scaler for future use if requested
    if save_model:
        joblib.dump(knn_model, f"{save_dir}knn_model.pkl")
        joblib.dump(scaler, f"{save_dir}scaler.pkl")
        print(f"✅ Models saved to {save_dir}")

    return knn_model, scaler

# Run the full pipeline on the specified data file
train_and_evaluate_knn('/kaggle/input/prepreocessednewdata/preprocessed_data.npy')
