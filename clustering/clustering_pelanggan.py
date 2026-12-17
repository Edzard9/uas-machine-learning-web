"""Clustering pelanggan dengan K-Means, eksperimen cluster 2, 3, dan 4.
Dataset: dataset_pelanggan.csv (300 baris, tanpa label).
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("../dataset/dataset_pelanggan.csv")
fitur = list(df.columns)
X = StandardScaler().fit_transform(df[fitur])

for k in (2, 3, 4):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    label = model.fit_predict(X)
    print(f"Cluster {k}: silhouette {silhouette_score(X, label):.3f}, "
          f"inertia {model.inertia_:.1f}, jumlah anggota {pd.Series(label).value_counts().sort_index().tolist()}")
    hasil = df.assign(cluster=label)
    print(hasil.groupby("cluster")[fitur].mean().round(2).to_string())
    print()
