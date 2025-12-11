import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib  # for saving the model

# --- Load CSV ---
df = pd.read_csv('pose_keypoints_all.csv')

# --- Split features and labels ---
LABEL_COLS = [' chin up', ' looks good', ' shoulders back', ' sit up', ' straighten head']
X = df.drop(columns=LABEL_COLS)
y = df[LABEL_COLS]

# --- Train / Val / Test Split ---
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.18, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.18, random_state=42)

# --- XGBoost Model ---
model = MultiOutputClassifier(XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric='logloss'
))

# --- Train ---
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)

label_accs = []
for i, col in enumerate(LABEL_COLS):
    acc = accuracy_score(y_test[col], y_pred[:, i])
    label_accs.append(acc)
    print(f"{col}: {acc:.4f}")

overall_acc = np.mean(label_accs)
precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

print(f"\nOverall Accuracy:  {overall_acc:.4f}")
print(f"Overall Precision: {precision:.4f}")
print(f"Overall Recall:    {recall:.4f}")
print(f"Overall F1-score:  {f1:.4f}")

# --- Save the model ---
joblib.dump(model, "posture_xgboost.pkl")
print("\n💾 XGBoost model saved as posture_xgboost.pkl successfully!")
