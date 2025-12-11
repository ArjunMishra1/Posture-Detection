import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Load CSV
df = pd.read_csv('pose_keypoints_all.csv')

# Define label columns
LABEL_COLS = [' chin up', ' looks good', ' shoulders back', ' sit up', ' straighten head']

# Separate features and labels
X = df.drop(columns=LABEL_COLS).values
y = df[LABEL_COLS].values

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape for 1D CNN: (samples, timesteps, features)
X = X[..., np.newaxis]  # shape: (samples, num_features, 1)

# Train/validation/test split
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.18, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.18, random_state=42)

# Build 1D CNN
model = Sequential([
    Conv1D(64, 3, activation='relu', input_shape=(X.shape[1], 1)),
    MaxPooling1D(2),
    Conv1D(128, 3, activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(LABEL_COLS), activation='sigmoid')  # multi-label output
])

# Compile
model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])

# Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

# Predict
y_pred = (model.predict(X_test) > 0.5).astype(int)

precision = precision_score(y_test, y_pred, average='micro', zero_division=0)
recall = recall_score(y_test, y_pred, average='micro', zero_division=0)
f1 = f1_score(y_test, y_pred, average='micro', zero_division=0)

# Exact match accuracy
accuracy = (y_pred == y_test).all(axis=1).mean()

print("\n--- Overall Metrics ---")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
