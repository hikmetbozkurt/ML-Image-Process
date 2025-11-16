from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import numpy as np
from PIL import Image
import pathlib

images_dir = pathlib.Path(__file__).parent.parent / 'images'
labels_file = pathlib.Path(__file__).parent.parent / 'labels.csv'

labels_df = pd.read_csv(labels_file)
images = []
labels = []

for idx, row in labels_df.iterrows():
    img_path = images_dir / row['filename']
    if img_path.exists():
        try:
            img = Image.open(img_path)
            img = img.convert('RGB')
            img_array = np.array(img)
            if img_array is not None:
                images.append(img_array)
                labels.append(row['label'])
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            continue

features = []
for img in images:
    img_rgb = img
    fv = []
    for ch in range(3):
        d = img_rgb[:, :, ch].flatten()
        fv.extend([np.mean(d), np.std(d), np.var(d), np.median(d), np.min(d), np.max(d)])
        fv.extend((np.histogram(d, bins=32, range=(0, 256))[0] / len(d))[:10])
    g = (0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]).flatten()
    fv.extend([np.mean(g), np.std(g), np.var(g)])
    features.append(fv)

X = np.array(features)

le = LabelEncoder()
y = le.fit_transform(labels)
unique_labels = le.classes_

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

svm_model = SVC(kernel='rbf', C=10.0, gamma=0.01, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Cross-Validation (SVM Model):")
cv_scores = cross_val_score(svm_model, X_scaled, y, cv=cv, scoring='accuracy')
print(f"Accuracy Scores: {cv_scores}")
print(f"Mean Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

y_pred = cross_val_predict(svm_model, X_scaled, y, cv=cv)

print("\nClassification Report (SVM Model):")
print(classification_report(y, y_pred, target_names=unique_labels))

print("Confusion Matrix (SVM Model):")
print(confusion_matrix(y, y_pred))
