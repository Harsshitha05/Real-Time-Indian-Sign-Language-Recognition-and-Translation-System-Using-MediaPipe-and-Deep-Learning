# train_model_words_enhanced.py

import numpy as np
import joblib
import json
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

X = np.load("isl_landmarks_words.npy")
y = np.load("isl_labels_words.npy")

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Train MLP model
mlp = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500, random_state=42)
mlp.fit(X_train, y_train)

# Evaluate
y_pred = mlp.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(
    y_test,
    y_pred,
    labels=np.unique(y_test),
    target_names=le.inverse_transform(np.unique(y_test))
))

# Save model and preprocessing components
joblib.dump(mlp, "model_words.pkl")
joblib.dump(scaler, "scaler_words.pkl")
joblib.dump(le, "label_encoder_words.pkl")

# Save model info
with open("model_info_words.json", "w") as f:
    json.dump({
        "classes": le.classes_.tolist(),
        "input_shape": X.shape[1],
        "model_type": "MLP"
    }, f, indent=4)

print("Training complete and model saved!")
