import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, hilbert, correlate, hamming

# Load dataset from CSV into a DataFrame, selecting only relevant signal columns
df = pd.read_csv(r'D:\masterThesis\data\raw\adc_withbaby1.csv')
df = df.iloc[:, 16:]  # Drop metadata columns and keep only signal data

# Prepare an array to store peak indices (currently unused)
peak = np.zeros((len(df.index),), dtype=int)

# Define the frequency range of interest (in kHz)
range_min, range_max = 30, 50

# Loop over each row in the DataFrame (each row = one signal)
for i in range(len(df.index)):
    f = df.iloc[i, :]  # Extract the i-th signal

    # Signal and sampling parameters
    n = len(f)         # Number of samples
    Fs = 1953125       # Sampling frequency in Hz
    dt = 1 / Fs        # Time between samples
    time = np.arange(n) / Fs  # Time axis for plotting

    # FFT and Power Spectral Density (PSD)
    fhat = np.fft.fft(f, n)                # Compute FFT
    PSD = fhat * np.conj(fhat) / n         # Compute PSD
    freq = (1 / (dt * n)) * np.arange(n) / 1000  # Frequency axis in kHz
    L = np.arange(1, n // 2, dtype='int')  # Keep only positive frequencies

    # Focus analysis on the desired frequency range (30–50 kHz)
    freq_range_mask = (freq >= range_min) & (freq <= range_max)
    L_range = L[freq_range_mask[L]]  # Indices in the desired frequency band

    # Simple threshold filtering in the frequency domain
    indices = PSD > 1.5           # Filter threshold
    PSDclean = PSD * indices      # Masked PSD
    fhat = fhat * indices         # Filtered FFT spectrum
    ffilt = np.fft.ifft(fhat)     # Back to time domain (filtered signal)

    # Apply Hilbert transform to get the analytic signal
    analytical_signal = hilbert(ffilt.real)
    env = np.abs(analytical_signal)  # Compute the signal envelope

    # Detect peaks in the envelope
    x, _ = find_peaks(env, distance=n)  # `distance=n` restricts to one peak (possibly too strict)

    # Autocorrelation of the filtered signal
    autocorr_signal = correlate(ffilt.real, ffilt.real, mode='full')
    autocorr_signal = autocorr_signal[autocorr_signal.size // 2:]  # Keep only positive lags

    # Apply Hamming window to autocorrelation to smooth it
    window = hamming(len(autocorr_signal))
    windowed_signal = autocorr_signal * window

    # FFT of the windowed autocorrelation
    fft_windowed = np.fft.fft(windowed_signal)
    PSD_windowed = fft_windowed * np.conj(fft_windowed) / len(windowed_signal)
    freq_windowed = (1 / (dt * len(windowed_signal))) * np.arange(len(fft_windowed)) / 1000  # Frequency in kHz
    L_windowed = np.arange(1, len(fft_windowed) // 2, dtype='int')

    # Plotting results
    fig, axs = plt.subplots(3, 1, figsize=(10, 8))  # 3 vertically stacked subplots

    # Plot 1: Original signal
    axs[0].plot(time, f, label='Noisy')
    axs[0].set_xlim(time[0], time[-1])
    axs[0].set_xlabel('Time (s)')
    axs[0].set_ylabel('Amplitude')
    axs[0].legend()
    axs[0].set_title('Original Noisy Signal')

    # Plot 2: Filtered signal with envelope and peak
    axs[1].plot(time, ffilt.real, label='Filtered Signal')
    axs[1].plot(time, env, label='Envelope')
    axs[1].plot(time[x], env[x], "x", label='Peaks', color='red')
    axs[1].set_xlim(time[0], time[-1])
    axs[1].set_xlabel('Time (s)')
    axs[1].set_ylabel('Amplitude')
    axs[1].legend()
    axs[1].set_title('Filtered Signal with Envelope and Peaks')

    # Plot 3: FFT of original and filtered signal (30–50 kHz band)
    axs[2].plot(freq[L_range], np.abs(PSD[L_range]), color='c', linewidth=1, label='Original')
    axs[2].plot(freq[L_range], np.abs(PSDclean[L_range]), color='k', linewidth=1.5, label='Filtered')
    axs[2].set_xlim(range_min, range_max)
    axs[2].set_xlabel('Frequency (kHz)')
    axs[2].set_ylabel('Power')
    axs[2].legend()
    axs[2].set_title('FFT of Signal (30–50 kHz)')

    # Optional Plot 4: Uncomment to view FFT of windowed autocorrelation
    # axs[3].plot(freq_windowed[L_windowed], np.abs(PSD_windowed[L_windowed]), color='b', linewidth=1.5)
    # axs[3].set_xlim(range_min, range_max)
    # axs[3].set_xlabel('Frequency (kHz)')
    # axs[3].set
