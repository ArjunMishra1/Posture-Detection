import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- CONFIG ---
IMAGE_SIZE = (128, 128)
LABEL_COLS = ['chin up', 'looks good', 'shoulders back', 'sit up', 'straighten head']

def load_dataset(folder_path):
    """
    Loads images and their multi-labels from a folder containing _classes.csv.
    """
    csv_path = os.path.join(folder_path, "_classes.csv")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    X, y = [], []

    print(f"\n📂 Loading from: {folder_path}")
    for _, row in df.iterrows():
        img_path = os.path.join(folder_path, row['filename'])
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            img = cv2.resize(img, IMAGE_SIZE)
            X.append(img)
            y.append(row[LABEL_COLS].values)
        else:
            print(f"⚠️ Missing file: {img_path}")

    return np.array(X) / 255.0, np.array(y, dtype=np.float32)

# --- LOAD TRAIN, VALID, TEST DATA ---
X_train, y_train = load_dataset("train")
X_val, y_val = load_dataset("valid")
X_test, y_test = load_dataset("test")

print(f"\n✅ Loaded datasets:")
print(f"Train: {len(X_train)} images")
print(f"Valid: {len(X_val)} images")
print(f"Test : {len(X_test)} images")

# --- DATA AUGMENTATION ---
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)
datagen.fit(X_train)

# --- MODEL ---
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(len(LABEL_COLS), activation='sigmoid')
])

# --- COMPILE ---
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- TRAIN ---
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    validation_data=(X_val, y_val),
    epochs=30
)

# --- EVALUATE ---
y_pred = model.predict(X_test)
y_pred_binary = (y_pred >= 0.5).astype(int)

# Compute metrics
overall_acc = accuracy_score(y_test, y_pred_binary)
overall_precision = precision_score(y_test, y_pred_binary, average='samples')
overall_recall = recall_score(y_test, y_pred_binary, average='samples')
overall_f1 = f1_score(y_test, y_pred_binary, average='samples')

print("\n--- Overall Performance Metrics ---")
print(f"Accuracy : {overall_acc:.4f}")
print(f"Precision: {overall_precision:.4f}")
print(f"Recall   : {overall_recall:.4f}")
print(f"F1-Score : {overall_f1:.4f}")

# --- Plot Training Curves ---
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='o')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', marker='o')
plt.plot(history.history['val_loss'], label='Validation Loss', marker='o')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=300)
print("💾 Graph saved successfully as training_curves.png")

plt.show()

# --- SAVE MODEL ---
model.save("posture_cnn_medium.h5")
print("\n💾 Model saved successfully!")