import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm_model = SVC(kernel='rbf', C=10.0, gamma=0.01, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
mlp_model = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=5000, early_stopping=True, validation_fraction=0.1, alpha=0.0001, learning_rate_init=0.001, batch_size=32, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

svm_scores = cross_val_score(svm_model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
rf_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
mlp_scores = cross_val_score(mlp_model, X_train_scaled, y_train, cv=cv, scoring='accuracy')

print(f"SVM Accuracy: {svm_scores.mean():.4f}")
print(f"RandomForest Accuracy: {rf_scores.mean():.4f}")
print(f"MLP Accuracy: {mlp_scores.mean():.4f}")

svm_model.fit(X_train_scaled, y_train)
y_pred = svm_model.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest accuracy: {test_accuracy:.4f}\n")

y_test_labels = le.inverse_transform(y_test)
y_pred_labels = le.inverse_transform(y_pred)

print("Classification Report:")
print(classification_report(y_test_labels, y_pred_labels))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test_labels, y_pred_labels)
print(cm)
