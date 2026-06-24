import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pywt
from scipy.signal import get_window, find_peaks, correlate
from scipy.stats import kurtosis, skew, entropy
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA

# 1. Load signal data from multiple CSV files and associate each with a label
def read_and_prepare_data(dataset_path, labels):
    data_list = []
    for file_path, label in zip(dataset_path, labels):
        dataframe = pd.read_csv(file_path, header=None)
        df = dataframe.iloc[:, 16:]  # Extract signal portion (drop metadata)
        data_list.append((df, label))
    return data_list

# 2. Apply a windowing function to reduce spectral leakage in FFT
def apply_window(signal, window_type='hann'):
    window = get_window(window_type, len(signal))
    return signal * window

# 3. Extract multiple statistical, spectral, and temporal features
def extract_features(data_list, dt):
    all_features = []
    low_freq, high_freq = 30000, 50000  # Frequency band of interest

    for df, label in data_list:
        # Initialize lists to collect features for each row
        sinad_list, peak_counts, peaks_list = [], [], []
        spec_centroids, zcrs, wavelet_entropies = [], [], []
        kurtosis_list, skewness_list, autocorr_max_list = [], [], []

        for i in range(len(df.index)):
            f = df.iloc[i, :].values.astype(np.float32)
            windowed_signal = apply_window(f)
            n = len(windowed_signal)

            # FFT and PSD computation
            fhat = np.fft.fft(windowed_signal, n)
            freqs = np.fft.fftfreq(n, dt)
            PSD = fhat * np.conj(fhat) / n

            # Filter frequencies in desired band
            freq_mask = (freqs >= low_freq) & (freqs <= high_freq) & (freqs > 0)
            fhat_filtered = fhat[freq_mask]
            PSD_filtered = PSD[freq_mask]
            freqs_filtered = freqs[freq_mask]

            # SINAD (Signal-to-Noise and Distortion)
            signal_power = np.sum(np.abs(fhat_filtered) ** 2)
            noise_power = np.sum(np.abs(fhat[~freq_mask]) ** 2) + 1e-10
            sinad = 10 * np.log10(signal_power / noise_power)
            sinad_list.append(sinad)

            # Peak count and position in the frequency domain
            peaks, _ = find_peaks(np.abs(fhat_filtered))
            peak_counts.append(len(peaks))
            peaks_list.append(peaks[0] if len(peaks) > 0 else -1)

            # Spectral centroid
            psd_sum = np.sum(np.abs(PSD_filtered)) + 1e-10
            centroid = np.sum(freqs_filtered * np.abs(PSD_filtered)) / psd_sum
            spec_centroids.append(centroid)

            # Zero-crossing rate
            zcr = ((windowed_signal[:-1] * windowed_signal[1:]) < 0).sum() / len(windowed_signal)
            zcrs.append(zcr)

            # Wavelet entropy (energy distribution across wavelet decomposition)
            coeffs = pywt.wavedec(windowed_signal, wavelet='db4', level=4)
            energy_per_level = [np.sum(np.square(c)) for c in coeffs]
            total_energy = np.sum(energy_per_level) + 1e-10
            norm_energy = [e / total_energy for e in energy_per_level]
            wavelet_entropies.append(entropy(norm_energy + [1e-10]))

            # Higher-order statistics
            kurtosis_list.append(kurtosis(windowed_signal))
            skewness_list.append(skew(windowed_signal))

            # Max autocorrelation (excluding zero lag)
            autocorr = correlate(windowed_signal, windowed_signal, mode='full')
            autocorr_max = np.max(autocorr[len(autocorr)//2:])
            autocorr_max_list.append(autocorr_max)

        # Create a feature DataFrame for each file
        features = pd.DataFrame({
            'sinad': sinad_list,
            'peak_count': peak_counts,
            'peak_position': peaks_list,
            'spec_centroid': spec_centroids,
            'zcr': zcrs,
            'wavelet_entropy': wavelet_entropies,
            'kurtosis': kurtosis_list,
            'skewness': skewness_list,
            'autocorr_max': autocorr_max_list,
            'label': [label] * len(df.index)
        })
        all_features.append(features)

    return pd.concat(all_features, ignore_index=True)

# 4. Save features to a .npy file
def save_to_npy(features_df, filename='preprocessed_core6.npy'):
    np.save(filename, features_df.to_numpy())
    print(f"✅ Features saved to {filename}")

# 5. Load saved features and print basic insights
def load_and_analyze(filepath):
    data = np.load(filepath, allow_pickle=True)
    columns = [
        'sinad', 'peak_count', 'peak_position',
        'spec_centroid', 'zcr', 'wavelet_entropy',
        'kurtosis', 'skewness', 'autocorr_max', 'label'
    ]
    df = pd.DataFrame(data, columns=columns)

    print("\n📊 First 10 Samples:")
    print(df.head(10))
    print("\n📈 Feature Means by Label:")
    print(df.groupby("label").mean(numeric_only=True))
    return df

# 6. Analyze correlations, select features, and apply PCA for visualization
def analyze_features(df):
    X = df.drop(columns=['label']).astype(float)
    y = df['label']

    # Heatmap of correlations between features
    corr = X.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Random Forest for feature importance
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
    importance_df.sort_values(by='Importance', ascending=False, inplace=True)

    # Bar plot of feature importances
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Importance', y='Feature', data=importance_df)
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.show()

    # SelectKBest using ANOVA F-score
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X, y)
    scores = selector.scores_
    kbest_df = pd.DataFrame({'Feature': X.columns, 'ANOVA F-score': scores})
    kbest_df.sort_values(by='ANOVA F-score', ascending=False, inplace=True)

    plt.figure(figsize=(8, 6))
    sns.barplot(x='ANOVA F-score', y='Feature', data=kbest_df)
    plt.title("SelectKBest ANOVA F-scores")
    plt.tight_layout()
    plt.show()

    # Eliminate features with high correlation (redundancy)
    corr_matrix = X.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    redundant_features = [col for col in upper_tri.columns if any(upper_tri[col] > 0.9)]
    print(f"\n📌 Dropping highly correlated features: {redundant_features}")
    X_reduced = X.drop(columns=redundant_features)

    # Re-run Random Forest on reduced features
    rf_reduced = RandomForestClassifier(random_state=42)
    rf_reduced.fit(X_reduced, y)
    reduced_importances = rf_reduced.feature_importances_
    imp_df = pd.DataFrame({
        'Feature': X_reduced.columns,
        'Importance': reduced_importances
    }).sort_values(by='Importance', ascending=False)

    # Select features above importance threshold
    threshold = 0.02
    selected_features = imp_df[imp_df['Importance'] > threshold]['Feature'].tolist()
    print(f"\n✅ Selected Features (Importance > {threshold}): {selected_features}")
    X_final = X_reduced[selected_features]

    # PCA for 2D visualization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_final)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df['label'] = y.values

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='label', alpha=0.7)
    plt.title("PCA after Redundancy & Importance Filtering")
    plt.tight_layout()
    plt.show()

    # Save final features
    final_df = X_final.copy()
    final_df['label'] = y
    final_df.to_csv("cleaned_features.csv", index=False)
    np.save("selected_features_core6.npy", final_df.to_numpy())
    print("🧼 Saved reduced feature set to cleaned_features.csv and selected_features_core6.npy")

    return imp_df, selected_features, pca_df

# ---------------------------------------------
# MAIN EXECUTION
if __name__ == "__main__":
    start_time = time.time()

    # List of dataset paths and corresponding labels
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

    labels = [
        'baby_with_cap', 'baby_with_cap',
        'baby_without_cap', 'baby_without_cap',
        'empty_baby_seat', 'empty_baby_seat',
        'no_baby_seat', 'no_baby_seat',
        'baby_with_sunshield', 'baby_with_sunshield'
    ]

    Fs = 1953125  # Sampling frequency
    dt = 1 / Fs   # Time resolution

    # Step-by-step execution
    data_list = read_and_prepare_data(dataset_path, labels)
    features_df = extract_features(data_list, dt)

    # Convert multiclass labels to binary classification
    binary_map = {
        'baby_with_cap': 'baby_present',
        'baby_without_cap': 'baby_present',
        'baby_with_sunshield': 'baby_present',
        'empty_baby_seat': 'baby_absent',
        'no_baby_seat': 'baby_absent'
    }
    features_df['label'] = features_df['label'].map(binary_map)

    # Save extracted features
    save_to_npy(features_df, 'preprocessed_core6.npy')

    print("\n⏱️ Time taken:", round(time.time() - start_time, 2), "seconds")

    # Load and analyze features
    df = load_and_analyze('preprocessed_core6.npy')
    analyze_features(df)
