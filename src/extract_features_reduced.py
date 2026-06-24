import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pywt  # Still imported in case you re-extend features later
from scipy.signal import get_window, find_peaks, correlate
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA


def read_and_prepare_data(dataset_path, labels):
    """
    Reads multiple CSV files and prepares them by selecting specific columns.

    Parameters:
    - dataset_path: List of file paths to the datasets.
    - labels: List of labels corresponding to each dataset.

    Returns:
    - data_list: A list of tuples containing the prepared DataFrame and its corresponding label.
    """
    data_list = []

    for file_path, label in zip(dataset_path, labels):
        # Load the dataset with no header, assuming it doesn't have one
        dataframe = pd.read_csv(file_path, header=None)

        # Select columns starting from the 17th (index 16) onwards (signal data)
        df = dataframe.iloc[:, 16:]

        # Append DataFrame and label as tuple to the list
        data_list.append((df, label))

    return data_list


def apply_window(signal, window_type='hann'):
    """
    Applies a windowing function to a signal to reduce spectral leakage.

    Parameters:
    - signal: ndarray, the original signal to be windowed.
    - window_type: str or tuple, specifying the type of window to apply.

    Returns:
    - The windowed signal as an array.
    """
    # Validate window type input
    if not isinstance(window_type, (str, tuple)):
        raise ValueError("Window type must be a string or a tuple")

    # Generate the window based on the specified type and signal length
    window = get_window(window_type, len(signal))

    # Apply the window to the signal by element-wise multiplication
    return signal * window


def extract_features(data_list, dt):
    """
    Extracts features from each signal in the datasets, including SINAD, peak count,
    peak position, and autocorrelation maximum.

    Parameters:
    - data_list: List of tuples, where each tuple contains a DataFrame and a label.
    - dt: The time interval between samples, based on the sampling frequency.

    Returns:
    - combined_features: A DataFrame containing the extracted features for all datasets.
    """
    all_features = []

    # Constants for frequency range selection (30 kHz to 50 kHz)
    low_freq = 30000
    high_freq = 50000

    for df, label in data_list:
        # Initialize lists to store features for each signal in the dataset
        sinad_list = []
        peak_counts = []
        peaks_list = []
        autocorr_features = []

        for i in range(len(df.index)):
            f = df.iloc[i, :]

            # Apply window function to the signal to reduce edge effects in FFT
            windowed_signal = apply_window(f)

            # Fourier Transform for frequency analysis
            n = len(windowed_signal)
            fhat = np.fft.fft(windowed_signal, n)
            freqs = np.fft.fftfreq(n, dt)
            PSD = fhat * np.conj(fhat) / n  # Power Spectral Density

            # Select frequency range between 30 and 50 kHz
            range_mask = (freqs >= low_freq) & (freqs <= high_freq)
            fhat_filtered = fhat[range_mask]
            PSD_filtered = PSD[range_mask]

            # Calculate SINAD (Signal-to-Noise and Distortion Ratio)
            signal_power = np.sum(np.abs(fhat_filtered) ** 2)
            noise_power = np.sum(np.abs(fhat[~range_mask]) ** 2)
            sinad = 10 * np.log10(signal_power / noise_power)
            sinad_list.append(sinad)

            # Detect and count peaks in the selected frequency range
            peaks, _ = find_peaks(np.abs(fhat_filtered))
            peak_count = len(peaks)
            peak_counts.append(peak_count)

            # Store the first peak position or -1 if no peak found
            peaks_list.append(peaks[0] if len(peaks) > 0 else -1)

            # Autocorrelation to find periodic components in the signal
            autocorr = correlate(windowed_signal, windowed_signal, mode='full')
            autocorr = autocorr[len(autocorr) // 2:]  # Take second half (non-negative lags)
            autocorr_max = np.max(autocorr)
            autocorr_features.append(autocorr_max)

        # Combine extracted features into a DataFrame for the current dataset
        features = pd.DataFrame({
            'sinad': sinad_list,
            'peak_count': peak_counts,
            'peak_position': peaks_list,
            'autocorr_max': autocorr_features,
            'label': [label] * len(df.index)  # Assign label to all rows
        })

        # Append the features of the current dataset to the list of all features
        all_features.append(features)

    # Combine all feature DataFrames into one DataFrame for further analysis
    combined_features = pd.concat(all_features, ignore_index=True)

    # Print the extracted features for verification
    print("Extracted Features:")
    print(combined_features)

    return combined_features


def save_to_npy(features_df, filename='processed_data.npy'):
    """
    Save the processed features DataFrame to a .npy file.

    Parameters:
    - features_df: DataFrame containing the features to save.
    - filename: The filename for the saved .npy file.
    """
    np.save(filename, features_df.to_numpy())
    print(f"Data saved to {filename}")

def load_and_analyze(filepath):
    """
    Loads a saved NumPy feature file and converts it to a pandas DataFrame.
    Also displays the first few samples and feature-wise statistics grouped by label.

    Parameters:
    - filepath: Path to the .npy file containing feature data.

    Returns:
    - df: A pandas DataFrame containing the loaded features and labels.
    """
    data = np.load(filepath, allow_pickle=True)
    columns = ['peak_position', 'peak_count', 'autocorr_max', 'sinad', 'label']
    df = pd.DataFrame(data, columns=columns)

    # Display the first 10 samples for initial inspection
    print("\n📊 First 10 Samples:")
    print(df.head(10))

    # Show mean values of features grouped by label for insight into class differences
    print("\n📈 Feature Means by Label:")
    print(df.groupby("label").mean(numeric_only=True))
    return df

def analyze_features(df):
    """
    Performs detailed feature analysis including:
    - Correlation matrix to check feature relationships
    - Feature importances via Random Forest to assess predictive power
    - ANOVA F-score ranking for statistical significance
    - PCA visualization for dimensionality reduction and class separability

    Parameters:
    - df: DataFrame containing features and labels.

    Returns:
    - importance_df: Feature importances from Random Forest.
    - kbest_df: ANOVA F-scores.
    - pca_df: DataFrame with PCA components and labels.
    """
    # Separate features and target label
    X = df.drop(columns=['label']).astype(float)
    y = df['label']

    # Correlation Matrix to visualize linear relationships between features
    corr = X.corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Random Forest Importance for understanding feature relevance to classification
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
    importance_df.sort_values(by='Importance', ascending=False, inplace=True)

    plt.figure(figsize=(6, 4))
    sns.barplot(x='Importance', y='Feature', data=importance_df)
    plt.title("Random Forest Feature Importances (Binary)")
    plt.tight_layout()
    plt.show()

    # SelectKBest using ANOVA F-score to rank features based on variance between classes
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X, y)
    scores = selector.scores_
    kbest_df = pd.DataFrame({'Feature': X.columns, 'ANOVA F-score': scores})
    kbest_df.sort_values(by='ANOVA F-score', ascending=False, inplace=True)

    plt.figure(figsize=(6, 4))
    sns.barplot(x='ANOVA F-score', y='Feature', data=kbest_df)
    plt.title("SelectKBest ANOVA F-scores (Binary)")
    plt.tight_layout()
    plt.show()

    # PCA for reducing feature space to 2D and visualizing class clusters
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
    pca_df['label'] = y.values

    plt.figure(figsize=(6, 5))
    sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='label', alpha=0.7)
    plt.title("PCA of Binary Feature Set")
    plt.tight_layout()
    plt.show()

    # Return dataframes for further inspection or processing if needed
    return importance_df, kbest_df, pca_df

if __name__ == "__main__":
    start_time = time.time()

    # List of dataset CSV file paths
    dataset_path = [
        '/kaggle/input/thesis-dataset/adc_babywithcap.csv',
        '/kaggle/input/thesis-dataset/adc_babywithcap2.csv',
        '/kaggle/input/thesis-dataset/adc_withbaby1.csv',
        '/kaggle/input/thesis-dataset/adc_withbaby2.csv',
        '/kaggle/input/thesis-dataset/adc_withbabyseat1.csv',
        '/kaggle/input/thesis-dataset/adc_withbabyseat2.csv',
        '/kaggle/input/thesis-dataset/adc_withoutbabyseat1.csv',
        '/kaggle/input/thesis-dataset/adc_withoutbabyseat2.csv',
        '/kaggle/input/thesis-dataset/adc_withsunroofandbaby.csv',
        '/kaggle/input/thesis-dataset/adc_withsunroofandbaby2.csv'
    ]

    # Corresponding labels for each dataset to identify classes
    labels = [
        'baby_with_cap', 'baby_with_cap',
        'baby_without_cap', 'baby_without_cap',
        'empty_baby_seat', 'empty_baby_seat',
        'no_baby_seat', 'no_baby_seat',
        'baby_with_sunshield', 'baby_with_sunshield'
    ]

    Fs = 1953125  # Sampling frequency in Hz
    dt = 1 / Fs   # Sampling period in seconds

    # Read and prepare data, extracting relevant columns and assigning labels
    data_list = read_and_prepare_data(dataset_path, labels)
    # Extract numerical features from signal data
    features_df = extract_features(data_list, dt)

    # Map original multi-class labels to binary classes: baby_present vs baby_absent
    binary_map = {
        'baby_with_cap': 'baby_present',
        'baby_without_cap': 'baby_present',
        'baby_with_sunshield': 'baby_present',
        'empty_baby_seat': 'baby_absent',
        'no_baby_seat': 'baby_absent'
    }
    features_df['label'] = features_df['label'].map(binary_map)

    # Save extracted features to a .npy file for persistent storage
    save_to_npy(features_df, 'preprocessed_ppas.npy')

    print("\n⏱️ Time taken:", round(time.time() - start_time, 2), "seconds")

    # Load features from file and perform analysis (descriptive stats + visualizations)
    df = load_and_analyze('preprocessed_ppas.npy')
    analyze_features(df)

    end_time = time.time()
    print("Time taken to preprocess the data:", end_time - start_time, "seconds")
