import cv2
import mediapipe as mp
import os
import pandas as pd
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
DATASET_DIRS = ["train", "test", "valid"]  # folder names
OUTPUT_CSV = "pose_keypoints_all.csv"  # merged dataset

# ==========================================
# INITIALIZE MEDIAPIPE
# ==========================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

all_data = []

# ==========================================
# PROCESS EACH FOLDER
# ==========================================
for folder in DATASET_DIRS:
    print(f"\n📁 Processing folder: {folder}")

    label_file = os.path.join(folder, "_classes.csv")
    if not os.path.exists(label_file):
        print(f"⚠️ Label file not found in {folder}! Skipping...")
        continue

    # Load labels for this folder
    labels_df = pd.read_csv(label_file)
    labels_df["filename"] = labels_df["filename"].astype(str)

    # Process each image in the folder
    for img_name in tqdm(os.listdir(folder)):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(folder, img_name)
        image = cv2.imread(img_path)
        if image is None:
            continue

        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            row = []
            for lm in landmarks:
                row.extend([lm.x, lm.y, lm.z, lm.visibility])

            # Match the filename to the labels
            match = labels_df[labels_df["filename"] == img_name]
            if not match.empty:
                label_values = match.iloc[0].tolist()[1:]  # skip filename
                row.extend(label_values)
                all_data.append(row)
            else:
                print(f"⚠️ No label found for {img_name} in {folder}")

pose.close()

# ==========================================
# SAVE COMBINED CSV
# ==========================================
num_landmarks = 33
columns = []
for i in range(num_landmarks):
    columns += [f"x_{i}", f"y_{i}", f"z_{i}", f"vis_{i}"]

# Add label columns
label_columns = list(labels_df.columns[1:])  # same columns in all label files
columns += label_columns

df = pd.DataFrame(all_data, columns=columns)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ All pose keypoints + labels saved to {OUTPUT_CSV}")
