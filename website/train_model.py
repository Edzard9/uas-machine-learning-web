"""Latih model klasifikasi terbaik (Backpropagation) dan simpan untuk website."""
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

df = pd.read_csv("../dataset/dataset_kelulusan_mahasiswa.csv")
fitur = [c for c in df.columns if c != "status_kelulusan"]
X, y = df[fitur], df["status_kelulusan"]
scaler = StandardScaler().fit(X)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=42)
model.fit(scaler.transform(X), y)
with open("model_kelulusan.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler, "fitur": fitur}, f)
print("Model tersimpan, akurasi latih:", round(model.score(scaler.transform(X), y), 4))
