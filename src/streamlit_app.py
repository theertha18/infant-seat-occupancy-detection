import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time
import matplotlib.pyplot as plt
import io
from scipy.signal import get_window, correlate, find_peaks
from tensorflow.keras.models import load_model

# Label mappings for binary and multiclass classification results, with emojis for better UI clarity
label_mapping_binary = {0: "🚫 baby_absent", 1: "✅ baby_present"}
label_mapping_full = {
    0: 'baby_with_cap',
    1: 'baby_without_cap',
    2: 'empty_baby_seat',
    3: 'no_baby_seat',
    4: 'baby_with_sunshield'
}

# Applies a specified window function (e.g., Hann window) to the raw signal to reduce spectral leakage before FFT
def apply_window(signal, window_type='hann'):
    window = get_window(window_type, len(signal))
    return signal * window

# Extracts frequency domain and time domain features (peak positions, counts, autocorrelation, SINAD) from each row of a CSV
def extract_features_all_rows(file_path, dt):
    # Load raw signal data from CSV starting at 17th column onward (index 16)
    df = pd.read_csv(file_path, header=None).iloc[:, 16:]
    features = []
    signals = []

    low_freq, high_freq = 30000, 50000  # Frequency band of interest in Hz

    for i in range(len(df)):
        f = df.iloc[i, :].values.astype(np.float32)
        signals.append(f)

        # Apply window to reduce FFT artifacts
        windowed_signal = apply_window(f)
        n = len(windowed_signal)

        # Compute FFT and frequency bins
        fhat = np.fft.fft(windowed_signal, n)
        freqs = np.fft.fftfreq(n, dt)

        # Filter FFT spectrum to band of interest
        range_mask = (freqs >= low_freq) & (freqs <= high_freq)
        fhat_filtered = fhat[range_mask]

        # Calculate signal and noise power for SINAD metric
        signal_power = np.sum(np.abs(fhat_filtered) ** 2)
        noise_power = np.sum(np.abs(fhat[~range_mask]) ** 2) + 1e-10  # Avoid div by zero
        sinad = 10 * np.log10(signal_power / noise_power)

        # Count number of peaks in filtered FFT magnitude, get first peak position or -1 if none
        peaks, _ = find_peaks(np.abs(fhat_filtered))
        peak_count = len(peaks)
        peak_position = peaks[0] if len(peaks) > 0 else -1

        # Compute max autocorrelation from second half (non-negative lags) as feature
        autocorr = correlate(windowed_signal, windowed_signal, mode='full')
        autocorr_max = np.max(autocorr[len(autocorr) // 2:])

        features.append([peak_position, peak_count, autocorr_max, sinad])

    # Return extracted features as DataFrame and raw signals list
    feature_df = pd.DataFrame(features, columns=["peak_position", "peak_count", "autocorr_max", "sinad"])
    return feature_df, signals

# Plot raw ADC signal and its FFT spectrum for visualization using matplotlib and Streamlit
def plot_adc_and_fft(signal, dt):
    fig, axs = plt.subplots(2, 1, figsize=(8, 6))

    # Time domain plot with microsecond scale on x-axis
    time = np.arange(len(signal)) * dt
    axs[0].plot(time * 1e6, signal)  # µs scale
    axs[0].set_title("Raw ADC Signal")
    axs[0].set_xlabel("Time (µs)")
    axs[0].set_ylabel("Amplitude")

    # FFT magnitude spectrum plot (positive frequencies only, limited to 100 kHz)
    fhat = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(signal), dt)
    axs[1].plot(freqs[freqs > 0], np.abs(fhat[freqs > 0]))
    axs[1].set_xlim(0, 100000)  # 0 - 100 kHz range
    axs[1].set_title("FFT Spectrum")
    axs[1].set_xlabel("Frequency (Hz)")
    axs[1].set_ylabel("Magnitude")

    plt.tight_layout()
    st.pyplot(fig)  # Display plot in Streamlit

# Loads all ML/DL models and associated scalers from disk
def load_models_and_scaler():
    models = {
        # Uncomment and update paths as necessary
        # 'Random Forest': joblib.load(r"path_to_random_forest_model.pkl"),
        'CNN': load_model(r"D:\masterThesis\models\best_cnn_model.h5"),
        'KNN': joblib.load(r"D:\masterThesis\models\knn_model.pkl"),
        'MLP': joblib.load(r"D:\masterThesis\models\mlp_model.pkl"),
        'LSTM': load_model(r"D:\masterThesis\models\lstm_model.h5"),
        'SVM': joblib.load(r"D:\masterThesis\models\support_vector_machine_model_without_tuning.pkl"),
    }
    scalers = {
        'KNN': joblib.load(r"D:\masterThesis\models\knn_scaler.pkl"),
        'MLP': joblib.load(r"D:\masterThesis\models\mlp_scaler.pkl"),
        'LSTM': joblib.load(r"D:\masterThesis\models\lstm_scaler.pkl"),
        'Default': joblib.load(r"D:\masterThesis\models\scaler.pkl"),
        'ISO': joblib.load(r"D:\masterThesis\models\iso_scaler.pkl")
    }
    return models, scalers

# Runs prediction for all loaded models and anomaly detection on feature DataFrame
def predict_all(models, scalers, feature_df_original):
    feature_df = feature_df_original.copy()
    predictions = {"Row": list(range(len(feature_df)))}

    start_time = time.time()

    # Anomaly detection using Isolation Forest model and scaled features
    iso_model = joblib.load(r"D:\masterThesis\models\iso_model.pkl")
    X_iso_scaled = scalers['ISO'].transform(feature_df)
    iso_preds = iso_model.predict(X_iso_scaled)
    iso_scores = iso_model.decision_function(X_iso_scaled)

    # Rename columns for ML model input compatibility
    feature_temp = feature_df.copy()
    feature_temp.columns = [f'feature_{i}' for i in range(feature_temp.shape[1])]

    reshaped_cache = {}
    for name, model in models.items():
        scaler = scalers.get(name, scalers['Default'])
        X_scaled = scaler.transform(feature_temp)

        # Reshape input for CNN and LSTM models as required (samples, timesteps, channels)
        if name in ['CNN', 'LSTM']:
            if X_scaled.shape[1] not in reshaped_cache:
                reshaped_cache[X_scaled.shape[1]] = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
            X_input = reshaped_cache[X_scaled.shape[1]]
            preds = np.argmax(model.predict(X_input, verbose=0), axis=1)
        else:
            preds = model.predict(X_scaled)

        # Convert numeric predictions to human-readable labels with emojis
        predictions[name] = [label_mapping_binary[int(p)] for p in preds]

    # Append anomaly detection results to output
    predictions["Anomaly"] = ["✅ Normal" if p == 1 else "❌ Anomaly" for p in iso_preds]
    predictions["Anomaly Score"] = np.round(iso_scores, 3)

    elapsed = time.time() - start_time
    st.info(f"⚡ Inference latency: {elapsed:.3f} seconds for {len(feature_df)} rows")

    # Order columns for display
    ordered_cols = ['Row'] + list(models.keys()) + ['Anomaly', 'Anomaly Score']

    # Optional: Uncomment to show histogram of anomaly scores
    # st.subheader("📊 Anomaly Score Distribution (IsolationForest)")
    # fig, ax = plt.subplots(figsize=(7, 4))
    # ax.hist(iso_scores, bins=30, color='salmon', edgecolor='black')
    # ax.set_xlabel("Anomaly Score")
    # ax.set_ylabel("Frequency")
    # ax.set_title("Histogram of Anomaly Scores (Lower = More Anomalous)")
    # st.pyplot(fig)

    return pd.DataFrame(predictions)[ordered_cols]

# Function to highlight rows in the prediction DataFrame with anomaly detection result
def highlight_anomaly(row):
    return ['background-color: #990000' if row['Anomaly'] == '❌ Anomaly' else '' for _ in row]

# Streamlit UI layout and title
st.markdown("""
    <h1 style='text-align: center; white-space: nowrap; font-size: 36px;'>
        👶 Infant Seat Occupancy Detection
    </h1>
""", unsafe_allow_html=True)

# Define sampling frequency and calculate sample interval (dt)
sampling_frequency = 1953125
dt = 1 / sampling_frequency

# Load all models and scalers once on app startup
models, scalers = load_models_and_scaler()

# Section 1: Upload CSV or TXT file for batch processing
st.header("📂 Option 1: Upload CSV File ")
uploaded_file = st.file_uploader("Upload a test data file (.csv or .txt)", type=["csv", "txt"])

if uploaded_file:
    with st.spinner("Processing..."):
        # Special handling for .txt files that might have whitespace or comma delimiters
        if uploaded_file.name.endswith(".txt"):
            try:
                df_txt = pd.read_csv(uploaded_file, header=None, delim_whitespace=True)
            except:
                uploaded_file.seek(0)
                df_txt = pd.read_csv(uploaded_file, header=None, delimiter=',')

            # Convert loaded DataFrame back to CSV format in-memory for feature extraction function
            csv_buffer = io.StringIO()
            df_txt.to_csv(csv_buffer, index=False, header=False)
            csv_buffer.seek(0)
            feature_df, signals = extract_features_all_rows(csv_buffer, dt)
        else:
            # Normal CSV upload
            feature_df, signals = extract_features_all_rows(uploaded_file, dt)

        # Run prediction for all models on extracted features
        prediction_df = predict_all(models, scalers, feature_df)

        # Show error if anomaly detected
        if "❌ Anomaly" in prediction_df["Anomaly"].values:
            st.error("🚨 **Unrecognized Signal — Please Review**")

        st.success("✅ Predictions completed.")
        st.subheader("🔎 Model Predictions Per Row")

        # Highlight rows with anomalies in red
        styled_df = prediction_df.style.apply(highlight_anomaly, axis=1)
        st.dataframe(styled_df, use_container_width=True)

        # Provide button to download prediction results as CSV
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=prediction_df.to_csv(index=False).encode(),
            file_name="batch_predictions.csv",
            mime="text/csv"
        )

        # Allow user to visualize raw signal and FFT of a selected row from uploaded data
        st.subheader("📈 Visualize Signal for a Specific Row")
        if len(signals) > 1:
            selected_row = st.slider("Select Row to Plot", 0, len(signals) - 1, 0)
            plot_adc_and_fft(signals[selected_row], dt)
        elif len(signals) == 1:
            st.info("Only one signal found. Displaying it automatically.")
            plot_adc_and_fft(signals[0], dt)
        else:
            st.warning("⚠️ No signals were extracted. Please check the uploaded file format and contents.")

# Section 2: Manual feature input and prediction for quick testing or demonstration
st.header("🛠️ Option 2: Manual Feature Input")
peak_position = st.slider("Peak Position", 0, 100, 25)
peak_count = st.slider("Peak Count", 0, 100, 35)
autocorr_max = st.number_input("Autocorr Max", value=3.5e8, format="%.2e")
sinad = st.slider("SINAD (dB)", -50.0, 0.0, -6.0)

manual_features = pd.DataFrame([[peak_position, peak_count, autocorr_max, sinad]],
                               columns=["peak_position", "peak_count", "autocorr_max", "sinad"])

# Button triggers prediction on manually entered features and displays results
if st.button("🔍 Predict (Manual Features)"):
    pred_df = predict_all(models, scalers, manual_features)
    st.subheader("🔎 Prediction from Manual Input")
    st.write(pred_df.iloc[0])
