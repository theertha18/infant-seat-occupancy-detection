import numpy as np
import pandas as pd
import joblib
import os
from scipy.signal import get_window, correlate, find_peaks
from tensorflow.keras.models import load_model

# Label mappings for binary and multi-class classification
label_mapping_binary = {0: "🚫 baby_absent", 1: "✅ baby_present"}
label_mapping_full = {
    0: 'baby_with_cap',
    1: 'baby_without_cap',
    2: 'empty_baby_seat',
    3: 'no_baby_seat',
    4: 'baby_with_sunshield'
}

# Apply a window function (e.g., Hann window) to the signal to reduce spectral leakage
def apply_window(signal, window_type='hann'):
    window = get_window(window_type, len(signal))
    return signal * window

# Load test data from CSV, extract frequency-domain and time-domain features from each row
def load_and_prepare_test_data(file_path, dt):
    df = pd.read_csv(file_path, header=None)
    df = df.iloc[:, 16:]  # Use columns from index 16 onwards (assumed ADC data)

    # Initialize feature lists
    features = {
        'peak_position': [],
        'peak_count': [],
        'autocorr_max': [],
        'sinad': []
    }

    # Frequency band of interest for feature extraction (30kHz to 50kHz)
    low_freq, high_freq = 30000, 50000

    for i in range(len(df)):
        f = df.iloc[i, :].values.astype(np.float32)
        windowed_signal = apply_window(f)
        n = len(windowed_signal)

        # FFT and frequency calculation
        fhat = np.fft.fft(windowed_signal, n)
        freqs = np.fft.fftfreq(n, dt)

        # Filter FFT components within desired frequency band
        freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
        fhat_filtered = fhat[freq_mask]

        # Calculate Signal-to-Noise And Distortion ratio (SINAD)
        signal_power = np.sum(np.abs(fhat_filtered) ** 2)
        noise_power = np.sum(np.abs(fhat[~freq_mask]) ** 2) + 1e-10  # Avoid division by zero
        sinad = 10 * np.log10(signal_power / noise_power)

        # Find peaks in the filtered FFT magnitude spectrum
        peaks, _ = find_peaks(np.abs(fhat_filtered))
        peak_position = peaks[0] if len(peaks) > 0 else -1  # Use first peak or -1 if none found
        peak_count = len(peaks)

        # Autocorrelation maximum (second half corresponds to non-negative lags)
        autocorr = correlate(windowed_signal, windowed_signal, mode='full')
        autocorr_max = np.max(autocorr[len(autocorr) // 2:])

        # Append extracted features to the lists
        features['peak_position'].append(peak_position)
        features['peak_count'].append(peak_count)
        features['autocorr_max'].append(autocorr_max)
        features['sinad'].append(sinad)

    # Return features as a DataFrame
    return pd.DataFrame(features)

# Main prediction function that loads model and scaler, preprocesses test data, and outputs predictions
def predict_with_model(model_path, test_data_path, scaler_path, sampling_frequency, binary_mode=True):
    dt = 1 / sampling_frequency  # Sampling period in seconds

    # Extract features from test data
    test_features = load_and_prepare_test_data(test_data_path, dt)

    # Rename columns to match model training feature naming convention
    test_features.columns = [f"feature_{i}" for i in range(test_features.shape[1])]

    # Load scaler and apply scaling
    scaler = joblib.load(scaler_path)
    X_scaled = scaler.transform(test_features)

    # Load model depending on file extension and make predictions
    ext = os.path.splitext(model_path)[1]
    if ext == '.pkl':
        model = joblib.load(model_path)
        y_pred = model.predict(X_scaled)
    elif ext == '.h5':
        model = load_model(model_path)
        # Reshape input for CNN/LSTM (samples, timesteps, features=1)
        X_scaled = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
        y_pred = np.argmax(model.predict(X_scaled), axis=1)
    else:
        raise ValueError("Unsupported model type. Use .pkl for sklearn models or .h5 for Keras models")

    # Map numeric predictions to human-readable labels (binary or full)
    label_map = label_mapping_binary if binary_mode else label_mapping_full
    y_pred_labels = [label_map[int(label)] for label in y_pred]
    return y_pred_labels


# ======= Example usage =======
if __name__ == "__main__":
    sampling_frequency = 1953125
    test_data_path = r"D:\masterThesis\data\raw\adc_babywithcap.csv"
    model_path = r"D:\masterThesis\models\best_cnn_model.h5"
    scaler_path = r"D:\masterThesis\models\scaler.pkl"
    binary_mode = True  # True for binary classification, False for multi-class

    predictions = predict_with_model(
        model_path=model_path,
        test_data_path=test_data_path,
        scaler_path=scaler_path,
        sampling_frequency=sampling_frequency,
        binary_mode=binary_mode
    )

    # Print out the predictions per row
    print("✅ Predictions:")
    for i, label in enumerate(predictions):
        print(f"Row {i}: {label}")
