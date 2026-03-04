import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

os.makedirs("model", exist_ok=True)
os.makedirs("result/Train Results", exist_ok=True)

train_path = "dataset/exoTrain.csv"
test_path = "dataset/exoTest.csv"

print("Loading dataset...")

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop("LABEL", axis=1)
y_train = train_df["LABEL"]

X_test = test_df.drop("LABEL", axis=1)
y_test = test_df["LABEL"]

y_train = y_train.replace({2:1, 1:0})
y_test = y_test.replace({2:1, 1:0})

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training RandomForest model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

accuracy = accuracy_score(y_test, preds)
report = classification_report(y_test, preds, zero_division=0)

print("Accuracy:", accuracy)

with open("result/Train Results/results.txt", "w") as f:
    f.write("Exoplanet Detection Results\n")
    f.write("===========================\n\n")
    f.write(f"Accuracy: {accuracy}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Exoplanet","Exoplanet"],
    yticklabels=["No Exoplanet","Exoplanet"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("result/Train Results/confusion_matrix.png")

plt.close()

joblib.dump(model, "model/exoplanet_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("Model saved in model/")
print("Results saved in result/Train Results/")