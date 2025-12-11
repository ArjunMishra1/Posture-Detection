import cv2
import mediapipe as mp
import csv
import os
import time

# Initialize MediaPipe Pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Output CSV file
csv_file = "posture_dataset.csv"

# Define header (keypoints + label)
landmarks = [
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 'right_eye',
    'right_eye_outer', 'left_ear', 'right_ear', 'mouth_left', 'mouth_right', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_pinky',
    'right_pinky', 'left_index', 'right_index', 'left_thumb', 'right_thumb', 'left_hip',
    'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_heel',
    'right_heel', 'left_foot_index', 'right_foot_index'
]

header = []
for landmark in landmarks:
    header += [f"{landmark}_x", f"{landmark}_y", f"{landmark}_z", f"{landmark}_visibility"]
header.append("label")

# Creates CSV file and write header if not exists
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(header)


cap = cv2.VideoCapture(0)

print("Press 'g' for GOOD posture, 'b' for BAD posture, and 'q' to quit.")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Recolor image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # Make detection
        results = pose.process(image)

        # Recolor back to BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract landmarks
        try:
            landmarks_data = results.pose_landmarks.landmark

            # Draw landmarks on the frame
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )

            # Show the frame
            cv2.imshow('Posture Dataset Collection', image)

            # Wait for key press
            key = cv2.waitKey(10) & 0xFF

            if key == ord('g') or key == ord('b'):
                label = 'Good' if key == ord('g') else 'Bad'
                row = []
                for landmark in landmarks_data:
                    row += [landmark.x, landmark.y, landmark.z, landmark.visibility]
                row.append(label)

                # Save data to CSV
                with open(csv_file, mode='a', newline='') as f:
                    csv_writer = csv.writer(f)
                    csv_writer.writerow(row)

                print(f"[+] Frame captured and labeled as {label}")

            elif key == ord('q'):
                print("Exiting...")
                break

        except:
            # If no landmarks detected
            cv2.imshow('Posture Dataset Collection', image)
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()
