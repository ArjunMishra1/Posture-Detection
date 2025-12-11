import cv2
import mediapipe as mp
import numpy as np
import joblib

# -------------------------------
# Load trained XGBoost model
# -------------------------------
model = joblib.load("posture_xgboost.pkl")

# Labels (same as training)
LABEL_COLS = [' chin up', ' looks good', ' shoulders back', ' sit up', ' straighten head']

# -------------------------------
# Initialize MediaPipe Pose
# -------------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# -------------------------------
# Function to extract keypoints
# -------------------------------
def extract_keypoints(results):
    if not results.pose_landmarks:
        # 33 keypoints × 4 values = 132 features
        return np.zeros(33 * 4)
    
    keypoints = []
    for lm in results.pose_landmarks.landmark:
        keypoints.append(lm.x)
        keypoints.append(lm.y)
        keypoints.append(lm.z)           # add z-axis
        keypoints.append(lm.visibility)  # add visibility score
    return np.array(keypoints)


# -------------------------------
# Real-time Webcam Loop
# -------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for natural view
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Make detections
    results = pose.process(rgb)

    # Draw landmarks
    mp_drawing.draw_landmarks(
        frame,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
    )

    # Extract features
    keypoints = extract_keypoints(results).reshape(1, -1)

    # Make prediction
    preds = model.predict(keypoints)[0]

    # Prepare readable output
    active_labels = [LABEL_COLS[i].strip() for i, val in enumerate(preds) if val == 1]
    label_text = ", ".join(active_labels) if active_labels else "Unknown"

    # Display results
    cv2.putText(frame, f'Posture: {label_text}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Posture Detection', frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()
