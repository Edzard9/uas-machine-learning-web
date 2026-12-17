# Klasifikasi Kepuasan Layanan

Bagian Afandi, Kelompok 6, UAS Machine Learning Berbasis Web.

## Isi Folder

- `klasifikasi_layanan.py` — kode perbandingan KNN, Naive Bayes, dan Backpropagation.
- `hasil_perbandingan.csv` — tabel hasil akurasi dan waktu komputasi.
- `bab_klasifikasi.md` — Bab Klasifikasi untuk digabung ke laporan kelompok.
- `model_terbaik.pkl` — model terbaik (Backpropagation), sudah dilatih dengan semua 300 data, siap dimuat website.
- `model_terbaik_info.json` — keterangan model: nama algoritma, urutan fitur, dan aturan label.
- `requirements.txt` — library yang dibutuhkan.

## Cara Menjalankan

```bash
pip install -r requirements.txt
python klasifikasi_layanan.py
```

Kode membaca `dataset/dataset_layanan.csv` dari repo. Jika file itu tidak ada, kode mencari `dataset_layanan.csv` atau `dataset_layanan.xlsx` di folder ini.

## Ringkasan Hasil

Target dibuat dari skor kepuasan: skor 4 ke atas berarti Puas, di bawah 4 berarti Tidak Puas. Data dibagi 240 training dan 60 testing, lalu diuji lagi dengan cross validation 5-fold.

| Algoritma | Akurasi Testing | Akurasi CV 5-Fold | Waktu Komputasi |
|---|---|---|---|
| KNN | 78,33% | 73,00% | 0,0062 detik |
| Naive Bayes | 85,00% | 74,00% | 0,0042 detik |
| Backpropagation | 81,67% | 76,67% | 0,3582 detik |

Model terbaik yang dipilih adalah **Backpropagation** karena akurasi cross validation-nya paling tinggi, jadi hasilnya paling stabil di lima pembagian data yang berbeda. Naive Bayes memang paling tinggi pada satu kali data testing, tetapi turun pada cross validation. Waktu komputasi Backpropagation paling lama, namun masih di bawah setengah detik sehingga tetap ringan untuk website. Waktu komputasi bisa sedikit berbeda tergantung perangkat yang dipakai menjalankan.

Catatan untuk website: `model_terbaik.pkl` dibuat dengan scikit-learn 1.10.0, jadi website sebaiknya memakai versi yang sama (`scikit-learn==1.10.0`) agar tidak muncul peringatan perbedaan versi saat model dimuat.
