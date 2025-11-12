import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import cv2
import joblib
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

label_classes_df = pd.DataFrame({
    'encoded label': list(range(len(le.classes_))),
    'class name': le.classes_
})
label_classes_df.to_csv(pathlib.Path(__file__).parent.parent / 'label_classes.csv', index=False)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        max_iter=5000,
        early_stopping=True,
        validation_fraction=0.1,
        alpha=0.0001,
        learning_rate_init=0.001,
        batch_size=32,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

trained_models_dir = pathlib.Path(__file__).parent.parent / 'Trained-Models'
trained_models_dir.mkdir(exist_ok=True)
model_path = trained_models_dir / 'mlp weather classifier.joblib'
joblib.dump(pipeline, model_path)
