import pandas as pd
import numpy as np

# ---------------------------- File Paths ---------------------------- #
# Define the input and output file paths
csv_input_path = r'D:\masterThesis\dataset\adc_withsunroofandbaby.csv'
csv_output_path = r'D:\masterThesis\dataset\adc_withsunroofandbaby2.csv'

# ------------------------ Load and Split Data ------------------------ #
# Load the original CSV file into a DataFrame
df = pd.read_csv(csv_input_path)

# Split into two parts:
# - metadata: the first 17 columns (assumed to contain non-signal information)
# - signals: the remaining columns (assumed to be raw ADC signal values)
metadata = df.iloc[:, :17]
signals = df.iloc[:, 17:]

# ---------------------- Add Gaussian Noise --------------------------- #
# Ensure signal values are numeric (convert any problematic values to NaN)
signals_numeric = signals.apply(pd.to_numeric, errors='coerce')

# Generate Gaussian noise:
# - mean = 0
# - std dev = 2% of the absolute signal values (preserves relative scale)
noise = np.random.normal(loc=0, scale=0.02, size=signals_numeric.shape) * signals_numeric.abs()

# Add noise to the signal data to create the augmented signals
augmented_signals = signals_numeric + noise

# ---------------------- Recombine and Save --------------------------- #
# Concatenate metadata and the noisy signal data back together
augmented_df = pd.concat([metadata, augmented_signals], axis=1)

# Save the augmented data to a new CSV file
augmented_df.to_csv(csv_output_path, index=False, float_format='%.3f')

# -------------------------- Output Info ------------------------------ #
print(f"Augmented data with 2% noise saved to: {csv_output_path}")
print(f"Total rows: {len(augmented_df)}, Columns: {len(augmented_df.columns)}")
