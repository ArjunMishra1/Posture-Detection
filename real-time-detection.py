import cv2
import numpy as np
from tensorflow.keras.models import load_model

# --- Load Model ---
model = load_model("posture_vgg16.h5")  # or "vgg_posture_model.h5"
LABEL_COLS = ['chin up', 'looks good', 'shoulders back', 'sit up', 'straighten head']
IMG_SIZE = (224, 224)

# --- Open Webcam ---
cap = cv2.VideoCapture(0)

print("🎥 Webcam is on. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.resize(frame, IMG_SIZE)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    preds = model.predict(img)[0]
    preds_binary = (preds >= 0.5).astype(int)

    # Prepare labels to display
    active_labels = [LABEL_COLS[i] for i, val in enumerate(preds_binary) if val == 1]
    label_text = ", ".join(active_labels) if active_labels else "No clear posture detected"

    # Display on frame
    cv2.putText(frame, label_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)
    cv2.imshow("Posture Detection", frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
