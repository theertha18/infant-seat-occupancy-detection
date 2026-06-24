import numpy as np
import pandas as pd
import joblib
import shap

# Load the pre-trained Random Forest model from a .pkl file
model = joblib.load('/kaggle/input/random-forest-models/tuned_rf_random_model.pkl')

# Load the preprocessed features saved as a NumPy array with labels
data = np.load('/kaggle/input/feature-extracted-files/preprocessed_ppas.npy', allow_pickle=True)

# Define the feature and label column names matching the data structure
columns = ['peak_position', 'peak_count', 'autocorr_max', 'sinad', 'label']

# Convert the loaded NumPy array into a pandas DataFrame for easier manipulation
df = pd.DataFrame(data, columns=columns)

# Separate features (X) from target labels (y); convert features to float type for modeling
X = df.drop(columns=['label']).astype(float)
y = df['label']

# Create a SHAP explainer object specifically for tree-based models (e.g., Random Forest)
explainer = shap.TreeExplainer(model)

# Compute SHAP values for the entire feature set; shap_values is a list for each class in classification
shap_values = explainer.shap_values(X)

# Plot a global feature importance summary as a bar chart for class 1 (usually positive class)
shap.summary_plot(shap_values[1], X, plot_type="bar")

# Generate a detailed local explanation (waterfall plot) for the first instance in the dataset,
# showing how each feature contributes to the prediction for that sample
shap.plots.waterfall(shap.Explanation(
    values=shap_values[1][0],               # SHAP values for first sample and class 1
    base_values=explainer.expected_value[1],  # Expected model output (base value) for class 1
    data=X.iloc[0],                         # Feature values of the first sample
    feature_names=X.columns.tolist()       # Names of features for display
))
