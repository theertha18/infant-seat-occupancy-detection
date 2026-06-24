import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from keras_tuner import RandomSearch
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def load_preprocessed_data(filepath, allow_pickle=True):
    """
    Loads a .npy feature file and converts it into a DataFrame.

    Parameters:
        filepath (str): Path to .npy file
        allow_pickle (bool): Whether to allow pickled objects

    Returns:
        DataFrame: Extracted features with labels
    """
    # Load numpy array data from file with option to allow pickled objects
    data = np.load(filepath, allow_pickle=allow_pickle)
    # Create feature column names and add a label column name
    columns = [f'feature_{i}' for i in range(data.shape[1] - 1)] + ['label']
    # Convert loaded data to pandas DataFrame for easier manipulation
    features_df = pd.DataFrame(data, columns=columns)
    return features_df

def print_evaluation_metrics(y_test, y_pred, model_name):
    """
    Prints classification report and plots confusion matrix.

    Parameters:
        y_test: True labels
        y_pred: Predicted labels
        model_name (str): Model name for reporting
    """
    # Print detailed classification metrics (precision, recall, f1-score)
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred))

    # Compute confusion matrix and visualize it as a heatmap
    print(f"Confusion Matrix for {model_name}:")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
    plt.title(f"Confusion Matrix for {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

def build_lstm_model(hp, input_shape, num_classes):
    """
    Builds an LSTM model with tunable hyperparameters for Keras Tuner.

    Parameters:
        hp: Hyperparameter search space (Keras Tuner)
        input_shape: Input dimensions for LSTM
        num_classes: Number of output classes

    Returns:
        Compiled LSTM model
    """
    lstm_model = Sequential()
    # Add first LSTM layer with tunable units and return sequences True for stacking
    lstm_model.add(LSTM(units=hp.Int('units', 32, 128, step=32), return_sequences=True, input_shape=input_shape))
    # Add dropout layer with tunable rate to reduce overfitting
    lstm_model.add(Dropout(hp.Float('dropout', 0.2, 0.5, step=0.1)))
    # Add second LSTM layer (final LSTM, no return sequences)
    lstm_model.add(LSTM(units=hp.Int('units', 32, 128, step=32)))
    # Add another dropout layer with tunable rate
    lstm_model.add(Dropout(hp.Float('dropout', 0.2, 0.5, step=0.1)))
    # Output layer with softmax activation for multi-class classification
    lstm_model.add(Dense(num_classes, activation='softmax'))

    # Compile model with tunable optimizer and categorical crossentropy loss
    lstm_model.compile(
        optimizer=hp.Choice('optimizer', ['adam', 'rmsprop']),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return lstm_model

def train_lstm_with_tuning(X_train, X_test, y_train, y_test, num_classes):
    """
    Trains an LSTM model using Keras Tuner's RandomSearch.

    Parameters:
        X_train, X_test: Feature sets (reshaped for LSTM)
        y_train, y_test: One-hot encoded labels
        num_classes: Number of classes in classification

    Returns:
        best_lstm_model: Trained best model
    """
    # Define input shape for LSTM: (timesteps, features)
    input_shape = (X_train.shape[1], 1)

    # Initialize Keras Tuner RandomSearch with max 5 trials, 3 executions each for stability
    tuner = RandomSearch(
        lambda hp: build_lstm_model(hp, input_shape, num_classes),
        objective='val_accuracy',
        max_trials=5,
        executions_per_trial=3,
        directory='lstm_tuning',
        project_name='lstm_tune'
    )

    # Perform hyperparameter search with early stopping and validation data
    tuner.search(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

    # Retrieve the best model found during tuning
    best_lstm_model = tuner.get_best_models(num_models=1)[0]

    # Predict class probabilities on test set and decode predictions
    y_pred = np.argmax(best_lstm_model.predict(X_test), axis=1)
    # Print evaluation metrics for the best model
    print_evaluation_metrics(np.argmax(y_test, axis=1), y_pred, "LSTM (Tuned)")

    return best_lstm_model

def train_and_evaluate_lstm(filepath, save_model=True, save_dir='./'):
    """
    Loads data, trains and tunes LSTM, evaluates it, and optionally saves model.

    Parameters:
        filepath: Path to .npy feature file
        save_model: Whether to save model and scaler
        save_dir: Save directory for model and scaler

    Returns:
        Tuple: (Trained model, StandardScaler object)
    """
    # Load features and labels from the preprocessed data file
    features_df = load_preprocessed_data(filepath)
    X = features_df.drop(columns=['label'])
    y = features_df['label']

    # Encode categorical labels into integers for model compatibility
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(np.unique(y_encoded))

    # Calculate stratified test size proportion based on number of classes
    test_size_proportion = max(num_classes / len(y_encoded) + 0.05, 0.2)
    test_size_proportion = min(test_size_proportion, 0.5)  # Limit max test size to 50%

    # Perform stratified train/test split to maintain label distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=test_size_proportion,
        random_state=42,
        stratify=y_encoded
    )

    # Standardize features to zero mean and unit variance (important for LSTM performance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Reshape features for LSTM input: (samples, timesteps, features=1)
    X_train_lstm = np.expand_dims(X_train_scaled, axis=2)
    X_test_lstm = np.expand_dims(X_test_scaled, axis=2)
    # One-hot encode labels for categorical crossentropy loss
    y_train_lstm = to_categorical(y_train, num_classes)
    y_test_lstm = to_categorical(y_test, num_classes)

    # Train LSTM model with hyperparameter tuning
    lstm_model = train_lstm_with_tuning(X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, num_classes)

    # Save trained model and scaler if requested
    if save_model:
        lstm_model.save(f"{save_dir}lstm_model.h5")
        joblib.dump(scaler, f"{save_dir}scaler.pkl")
        print(f"✅ Models saved to {save_dir}")

    return lstm_model, scaler

# Run the full pipeline on the specified data file
train_and_evaluate_lstm('/kaggle/input/prepreocessednewdata/preprocessed_data (1).npy')
