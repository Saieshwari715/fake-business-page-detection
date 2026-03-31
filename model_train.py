import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("realistic_social_media_dataset.csv")

# -----------------------------
# FEATURE ENGINEERING (IMPORTANT)
# -----------------------------
df['follow_ratio'] = df['followers'] / (df['following'] + 1)

# -----------------------------
# ENCODE PLATFORM
# -----------------------------
le = LabelEncoder()
df['platform'] = le.fit_transform(df['platform'])

# -----------------------------
# FEATURES
# -----------------------------
features = [
    'followers',
    'following',
    'follow_ratio',   
    'posts',
    'account_age',
    'verified',
    'platform'
]

X = df[features]
y = df['is_fake']

# -----------------------------
# SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------
# MODEL
# -----------------------------
model = RandomForestClassifier(
    n_estimators=400,
    max_depth=12,
    min_samples_split=5,
    class_weight='balanced',
    random_state=42
)

# -----------------------------
# TRAIN
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# EVALUATE
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nDetailed Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# SAVE
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le, open("encoder.pkl", "wb"))

print("\nModel saved successfully!")