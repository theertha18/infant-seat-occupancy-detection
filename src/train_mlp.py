import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.stats import randint

def load_preprocessed_data(filepath, allow_pickle=True):
    """
    Loads preprocessed feature data from a .npy file.

    Parameters:
        filepath (str): Path to the .npy file
        allow_pickle (bool): If True, allows loading of object arrays

    Returns:
        DataFrame: Features and labels as a Pandas DataFrame
    """
    # Load numpy array from file, allowing pickled objects if specified
    data = np.load(filepath, allow_pickle=allow_pickle)
    # Generate feature column names plus one for the label column
    columns = [f'feature_{i}' for i in range(data.shape[1] - 1)] + ['label']
    # Convert the numpy array to a DataFrame for easier manipulation
    features_df = pd.DataFrame(data, columns=columns)
    return features_df


def print_evaluation_metrics(y_test, y_pred, model_name):
    """
    Prints classification report and confusion matrix for a given model.

    Parameters:
        y_test (array): True class labels
        y_pred (array): Predicted labels
        model_name (str): Name of the model for reporting

    Displays:
        - Classification report in text
        - Confusion matrix as heatmap
    """
    # Print detailed classification report with precision, recall, f1-score
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred))

    # Calculate confusion matrix
    print(f"Confusion Matrix for {model_name}:")
    cm = confusion_matrix(y_test, y_pred)
    # Plot confusion matrix using seaborn heatmap for visualization
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
    plt.title(f"Confusion Matrix for {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


# ---------------------------------------
# 🧠 MLP Training with Hyperparameter Tuning
# ---------------------------------------

def train_mlp_model_with_randomized_search(X_train, X_test, y_train, y_test):
    """
    Trains an MLPClassifier using RandomizedSearchCV to find optimal hyperparameters.

    Parameters:
        X_train (array): Scaled training feature set
        X_test (array): Scaled test feature set
        y_train (array): Training labels
        y_test (array): Test labels

    Returns:
        best_mlp_model: Trained MLP model with best parameters
    """
    # Define hyperparameter search space for tuning
    param_dist = {
        'hidden_layer_sizes': [(50,), (100,), (100, 100), (50, 50)],  # different layer configs
        'activation': ['logistic', 'relu', 'tanh'],                  # activation functions to try
        'solver': ['adam', 'sgd'],                                   # optimizers
        'alpha': [0.0001, 0.001, 0.01],                             # L2 penalty (regularization)
        'learning_rate': ['constant', 'adaptive']                   # learning rate schedule
    }

    # Initialize base MLP classifier with max iterations and random state for reproducibility
    mlp_model = MLPClassifier(max_iter=500, random_state=42)

    # Setup RandomizedSearchCV for hyperparameter tuning with 5-fold cross-validation
    random_search = RandomizedSearchCV(
        mlp_model,
        param_distributions=param_dist,
        n_iter=20,         # number of random parameter combinations to try
        cv=5,              # 5-fold cross-validation
        n_jobs=-1,         # use all available CPU cores
        random_state=42,
        verbose=1          # verbose output during fitting
    )

    # Run hyperparameter tuning on training data
    random_search.fit(X_train, y_train)

    # Get the best estimator (model) found during tuning
    best_mlp_model = random_search.best_estimator_
    print(f"\nBest Hyperparameters for MLP: {random_search.best_params_}")

    # Predict test data and evaluate model performance
    y_pred = best_mlp_model.predict(X_test)
    print_evaluation_metrics(y_test, y_pred, "Multi-Layer Perceptron (Randomized Search)")

    return best_mlp_model


# ---------------------------------------
# 🧪 Main Training and Evaluation Function
# ---------------------------------------

def train_and_evaluate_mlp(filepath, save_model=True, save_dir='./'):
    """
    Loads preprocessed data, trains an MLP model with tuning, and evaluates performance.

    Parameters:
        filepath (str): Path to .npy file with preprocessed features
        save_model (bool): Whether to save the trained model and scaler
        save_dir (str): Directory to save model and scaler

    Returns:
        Tuple: (trained model, fitted scaler)
    """
    # Load features and labels from the given file
    features_df = load_preprocessed_data(filepath)
    X = features_df.drop(columns=['label'])  # feature columns only
    y = features_df['label']                  # target labels

    # Encode string labels to integers
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Compute test size proportion dynamically based on dataset size and number of classes
    test_size_proportion = max(len(np.unique(y_encoded)) / len(y_encoded) + 0.05, 0.2)
    test_size_proportion = min(test_size_proportion, 0.5)  # cap at 50%

    # Split dataset into training and testing subsets with stratification for class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=test_size_proportion,
        random_state=42,
        stratify=y_encoded
    )

    # Scale features using StandardScaler for mean=0, std=1 normalization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train MLP with hyperparameter tuning via RandomizedSearchCV
    mlp_model = train_mlp_model_with_randomized_search(X_train_scaled, X_test_scaled, y_train, y_test)

    # Save trained model and scaler to disk if requested
    if save_model:
        joblib.dump(mlp_model, f"{save_dir}mlp_model.pkl")
        joblib.dump(scaler, f"{save_dir}scaler.pkl")
        print(f"Models saved to {save_dir}")

    return mlp_model, scaler

# Run the pipeline on the provided dataset
train_and_evaluate_mlp('/kaggle/input/prepreocessednewdata/preprocessed_data.npy')
