from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import numpy as np
import cv2
import pathlib

images_dir = pathlib.Path(__file__).parent.parent / 'images'
labels_file = pathlib.Path(__file__).parent.parent / 'labels.csv'

labels_df = pd.read_csv(labels_file)
images = []
labels = []

for idx, row in labels_df.iterrows():
    img_path = images_dir / row['filename']
    if img_path.exists():
        with open(img_path, 'rb') as f:
            img_bytes = f.read()
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(img)
            labels.append(row['label'])

features = []
for img in images:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fv = []
    for ch in range(3):
        d = img_rgb[:, :, ch].flatten()
        fv.extend([np.mean(d), np.std(d), np.var(d), np.median(d), np.min(d), np.max(d)])
        fv.extend((np.histogram(d, bins=32, range=(0, 256))[0] / len(d))[:10])
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).flatten()
    fv.extend([np.mean(g), np.std(g), np.var(g)])
    features.append(fv)

X = np.array(features)

le = LabelEncoder()
y = le.fit_transform(labels)
unique_labels = le.classes_

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    max_iter=5000,
    alpha=0.0001,
    learning_rate_init=0.001,
    batch_size=32,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Cross-Validation (MLP Model):")
cv_scores = cross_val_score(mlp_model, X_scaled, y, cv=cv, scoring='accuracy')
print(f"Accuracy Scores: {cv_scores}")
print(f"Mean Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

y_pred = cross_val_predict(mlp_model, X_scaled, y, cv=cv)

print("\nClassification Report (MLP Model):")
print(classification_report(y, y_pred, target_names=unique_labels))

print("Confusion Matrix (MLP Model):")
print(confusion_matrix(y, y_pred))
