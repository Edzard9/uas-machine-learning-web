"""
Klasifikasi kepuasan layanan - Bagian Afandi (Kelompok 6)
UAS Machine Learning Berbasis Web

Membandingkan tiga algoritma pada dataset_layanan (300 baris):
1. K-Nearest Neighbors (KNN)
2. Naive Bayes (Gaussian)
3. Backpropagation (MLPClassifier)

Target dibuat dari skor_kepuasan_1_5:
- skor >= 4  -> "Puas"
- skor <  4  -> "Tidak Puas"

Cara menjalankan (dari folder klasifikasi):
    pip install -r requirements.txt
    python klasifikasi_layanan.py

Hasil yang dibuat di folder ini:
- hasil_perbandingan.csv  : tabel akurasi dan waktu komputasi
- model_terbaik.pkl       : model terbaik, dilatih ulang dengan semua data
- model_terbaik_info.json : keterangan model untuk dipakai di website
"""

import json
import pickle
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FOLDER_INI = Path(__file__).resolve().parent

# Lima kolom fitur. Kolom skor_kepuasan_1_5 tidak dipakai sebagai fitur
# karena kolom itu yang diubah menjadi target.
FITUR = [
    "kunjungan_per_tahun",
    "waktu_tunggu_menit",
    "biaya_layanan_ribu_rupiah",
    "jarak_fasilitas_km",
    "jenis_layanan_digunakan",
]
KOLOM_SKOR = "skor_kepuasan_1_5"
BATAS_PUAS = 4.0


def cari_dataset():
    """Cari dataset di folder dataset/ pada repo, atau di folder ini."""
    calon = [
        FOLDER_INI.parent / "dataset" / "dataset_layanan.csv",
        FOLDER_INI / "dataset_layanan.csv",
        FOLDER_INI.parent / "dataset" / "dataset_layanan.xlsx",
        FOLDER_INI / "dataset_layanan.xlsx",
    ]
    for path in calon:
        if path.exists():
            return path
    raise FileNotFoundError(
        "dataset_layanan tidak ditemukan. Letakkan file CSV di folder "
        "dataset/ pada repo, sejajar dengan folder klasifikasi/."
    )


def buat_model():
    """Tiga model yang dibandingkan, masing-masing didahului StandardScaler.

    StandardScaler menyamakan skala fitur (biaya sampai ribuan, jarak hanya
    puluhan) supaya fitur berskala besar tidak mendominasi perhitungan jarak
    pada KNN dan proses belajar pada Backpropagation.
    """
    return {
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", GaussianNB()),
            ]
        ),
        "Backpropagation": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(50,),
                        activation="relu",
                        solver="adam",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def main():
    path_dataset = cari_dataset()
    if path_dataset.suffix == ".xlsx":
        df = pd.read_excel(path_dataset)
    else:
        df = pd.read_csv(path_dataset)

    print(f"Dataset: {path_dataset.name} ({len(df)} baris)")
    print(f"Data kosong per kolom:\n{df.isna().sum().to_string()}\n")

    # Membuat target dari skor kepuasan.
    df["label"] = df[KOLOM_SKOR].apply(
        lambda skor: "Puas" if skor >= BATAS_PUAS else "Tidak Puas"
    )
    print("Jumlah data per kelas:")
    print(df["label"].value_counts().to_string(), "\n")

    X = df[FITUR]
    y = df["label"]

    # Data dibagi 80% training dan 20% testing.
    # stratify menjaga perbandingan kelas Puas/Tidak Puas di kedua bagian,
    # random_state membuat hasil pembagian selalu sama setiap dijalankan.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Data training: {len(X_train)} baris")
    print(f"Data testing : {len(X_test)} baris\n")

    hasil = []
    for nama, model in buat_model().items():
        # Waktu komputasi diukur dari proses training sampai prediksi,
        # diulang 3 kali lalu diambil rata-ratanya agar lebih stabil.
        daftar_waktu = []
        prediksi = None
        for _ in range(3):
            mulai = time.perf_counter()
            model.fit(X_train, y_train)
            prediksi = model.predict(X_test)
            daftar_waktu.append(time.perf_counter() - mulai)
        waktu_rata_rata = sum(daftar_waktu) / len(daftar_waktu)

        # Akurasi rata-rata 5-fold cross validation sebagai penguat hasil,
        # supaya kesimpulan tidak hanya bergantung pada satu pembagian data.
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        skor_cv = cross_val_score(model, X, y, cv=cv)

        baris = {
            "algoritma": nama,
            "akurasi_testing": round(accuracy_score(y_test, prediksi), 4),
            "precision": round(
                precision_score(y_test, prediksi, average="weighted"), 4
            ),
            "recall": round(recall_score(y_test, prediksi, average="weighted"), 4),
            "f1_score": round(f1_score(y_test, prediksi, average="weighted"), 4),
            "akurasi_cv_5fold": round(skor_cv.mean(), 4),
            "waktu_komputasi_detik": round(waktu_rata_rata, 4),
        }
        hasil.append(baris)

        print(f"=== {nama} ===")
        print(f"Akurasi testing      : {baris['akurasi_testing']:.2%}")
        print(f"Precision / Recall   : {baris['precision']:.2%} / {baris['recall']:.2%}")
        print(f"F1-score             : {baris['f1_score']:.2%}")
        print(f"Akurasi CV 5-fold    : {baris['akurasi_cv_5fold']:.2%}")
        print(f"Waktu komputasi      : {baris['waktu_komputasi_detik']:.4f} detik")
        print("Confusion matrix (baris = data asli, kolom = prediksi):")
        print("                 Puas  Tidak Puas")
        matriks = confusion_matrix(y_test, prediksi, labels=["Puas", "Tidak Puas"])
        print(f"Puas           {matriks[0][0]:>6}  {matriks[0][1]:>10}")
        print(f"Tidak Puas     {matriks[1][0]:>6}  {matriks[1][1]:>10}\n")

    tabel = pd.DataFrame(hasil)
    tabel.to_csv(FOLDER_INI / "hasil_perbandingan.csv", index=False)
    print("Tabel perbandingan:")
    print(tabel.to_string(index=False), "\n")

    # Model terbaik dipilih dari akurasi cross validation 5-fold tertinggi.
    # Alasannya, akurasi satu kali pembagian data (60 data testing) mudah
    # naik-turun tergantung data mana yang masuk testing, sedangkan cross
    # validation menguji model pada lima pembagian berbeda sehingga
    # hasilnya lebih stabil. Akurasi testing dipakai sebagai penentu
    # jika nilai cross validation-nya seri.
    terbaik = max(
        hasil, key=lambda b: (b["akurasi_cv_5fold"], b["akurasi_testing"])
    )
    print(f"Model terbaik: {terbaik['algoritma']}")

    # Model terbaik dilatih ulang memakai semua 300 data, lalu disimpan.
    # File inilah yang nanti dimuat website untuk menu Prediksi.
    model_final = buat_model()[terbaik["algoritma"]]
    model_final.fit(X, y)
    with open(FOLDER_INI / "model_terbaik.pkl", "wb") as file_model:
        pickle.dump(model_final, file_model)

    info = {
        "algoritma": terbaik["algoritma"],
        "akurasi_testing": terbaik["akurasi_testing"],
        "akurasi_cv_5fold": terbaik["akurasi_cv_5fold"],
        "fitur": FITUR,
        "aturan_label": f"Puas jika skor_kepuasan_1_5 >= {BATAS_PUAS:g}, selain itu Tidak Puas",
        "kelas": ["Puas", "Tidak Puas"],
        "jumlah_data_latih_final": len(df),
    }
    with open(FOLDER_INI / "model_terbaik_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("Tersimpan: hasil_perbandingan.csv, model_terbaik.pkl, "
          "model_terbaik_info.json")


if __name__ == "__main__":
    main()
