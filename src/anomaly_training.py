import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load the preprocessed feature set
features = np.load("/kaggle/input/feature-extracted-files/preprocessed_ppas.npy", allow_pickle=True)

# Create DataFrame with appropriate column names
columns = ['peak_position', 'peak_count', 'autocorr_max', 'sinad', 'label']
df = pd.DataFrame(features, columns=columns)

# Convert string labels to binary format: 1 = baby_present, 0 = baby_absent
df['label'] = df['label'].map({'baby_present': 1, 'baby_absent': 0})

# Split into features and labels
X = df.drop(columns=['label'])
y = df['label']

# Standardize features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "iso_scaler.pkl")  # Save the scaler for reuse in deployment

# Ensure there's enough positive-class data for IsolationForest training
assert (y == 1).sum() > 10, "Not enough baby_present samples to train IsolationForest."

# Train IsolationForest using only baby_present class
iso_model = IsolationForest(contamination=0.07, random_state=42)
iso_model.fit(X_scaled[y == 1])  # Fit only on normal (positive) class

# Save the trained model
joblib.dump(iso_model, "iso_model.pkl")
print("Isolation Forest model and scaler saved.")

# Predict anomaly scores and binary predictions on the full dataset
anomaly_scores = iso_model.decision_function(X_scaled)  # Higher = more normal
predictions = iso_model.predict(X_scaled)  # 1 = normal, -1 = anomaly

# ----------- Visualization: Anomaly Score Distribution ----------- #
plt.figure(figsize=(10, 6))
sns.histplot(anomaly_scores, bins=50, kde=True, color='purple')
plt.title("Anomaly Score Distribution")
plt.xlabel("Anomaly Score")
plt.ylabel("Frequency")
plt.grid(True)
plt.tight_layout()
plt.savefig("anomaly_score_distribution.png")
plt.show()

# ----------- Evaluation: Confusion Matrix (Raw Model) ----------- #
cm = confusion_matrix(y, predictions == 1)  # 1 = normal, so 0 = anomaly
labels = ['Anomaly', 'Normal']
cmd = ConfusionMatrixDisplay(cm, display_labels=labels)
cmd.plot(cmap='Blues')
plt.title("Confusion Matrix: Anomaly Detection vs True Labels")
plt.tight_layout()
plt.savefig("anomaly_confusion_matrix.png")
plt.show()

# ----------- Rule-Based Enhancement (Hybrid Model) ----------- #
# Domain rule: if SINAD is weak and peak count is low, likely baby_absent
manual_flag = (df['sinad'] > -4) & (df['peak_count'] < 30)

# Override predictions using this rule
rule_predictions = predictions.copy()
rule_predictions[manual_flag] = -1  # Mark as anomaly

# Updated confusion matrix with rule logic applied
cm_rule = confusion_matrix(y, rule_predictions == 1)
cmd_rule = ConfusionMatrixDisplay(cm_rule, display_labels=labels)
cmd_rule.plot(cmap='Greens')
plt.title("Confusion Matrix (Model + Rule Override)")
plt.tight_layout()
plt.savefig("confusion_matrix_with_rule.png")
plt.show()

print("Rule-enhanced evaluation completed.")
