# train_classifier_enhanced.py
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import joblib
import os

# Load features and labels
features_path = "data_features.npy"
labels_path = "data_labels.npy"

if not os.path.exists(features_path) or not os.path.exists(labels_path):
    raise FileNotFoundError(
        "Please run preprocess_landmarks.py first to generate data_features.npy and data_labels.npy"
    )

features = np.load(features_path)
labels = np.load(labels_path)
print("Loaded features:", features.shape, "labels:", labels.shape)

# Encode string labels to integers
le = LabelEncoder()
y = le.fit_transform(labels)
num_classes = len(le.classes_)
print("Detected classes:", le.classes_)

# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(features)

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# Define enhanced MLP model
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Create models directory
os.makedirs("models", exist_ok=True)

# Callbacks
checkpoint = ModelCheckpoint(
    "models/model_best_enhanced.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=10,
    restore_best_weights=True,
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

# Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# Save final artifacts
model.save("models/model_final_enhanced.keras")
joblib.dump(le, "models/label_encoder.joblib")
joblib.dump(scaler, "models/scaler.joblib")

print("✅ Enhanced training complete. Model saved in ./models/")
