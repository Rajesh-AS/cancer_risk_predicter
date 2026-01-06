import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv("cancer_data.csv")


# Encode target column
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# Split features & target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Train Random Forest Model
# -------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.2f}")

# -------------------------
# Save model
# -------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/cancer_model.pkl")

print("✅ Model saved successfully")
