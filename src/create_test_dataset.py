import pandas as pd
import os

# Load the CSV file into a DataFrame
df = pd.read_csv('D:\\individualProject\\Dataset\\adc_plainwood_1m.csv')

# Delete the first 997 rows (keep rows from index 998 onwards)
df = df.iloc[998:]

# Define the output path and save the modified DataFrame as a new CSV
output_file_path = 'D:\\individualProject\\Dataset\\test_adc_steel_1m.csv'
df.to_csv(output_file_path, index=False)  # Save without the DataFrame index

# Set file permissions to 644 (owner can read/write; group and others can read)
os.chmod(output_file_path, 0o644)
