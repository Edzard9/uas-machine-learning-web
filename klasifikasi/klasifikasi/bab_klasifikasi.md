# Bab Klasifikasi

## 1. Tujuan

Bab ini membahas klasifikasi kepuasan layanan menggunakan tiga algoritma, yaitu K-Nearest Neighbors (KNN), Naive Bayes, dan Backpropagation. Ketiga algoritma dijalankan pada dataset yang sama, lalu dibandingkan akurasi dan waktu komputasinya. Hasil perbandingan dipakai untuk menentukan satu model terbaik yang kemudian digunakan pada aplikasi website.

## 2. Dataset

Dataset yang digunakan adalah dataset layanan dengan jumlah 300 baris data. Dataset ini memiliki lima kolom fitur dan satu kolom skor kepuasan.

| Kolom | Keterangan | Nilai Terkecil | Nilai Terbesar | Rata-Rata |
|---|---|---|---|---|
| kunjungan_per_tahun | Jumlah kunjungan dalam satu tahun | 0 | 20 | 5,14 |
| waktu_tunggu_menit | Waktu tunggu layanan dalam menit | 1,9 | 92,5 | 42,48 |
| biaya_layanan_ribu_rupiah | Biaya layanan dalam ribu rupiah | 20,3 | 1.556,8 | 455,32 |
| jarak_fasilitas_km | Jarak ke fasilitas dalam kilometer | 0,2 | 39,4 | 11,88 |
| jenis_layanan_digunakan | Jenis layanan yang digunakan, bernilai 1 sampai 5 | 1 | 5 | 2,39 |
| skor_kepuasan_1_5 | Skor kepuasan dengan skala 1 sampai 5 | 1,6 | 5 | 3,58 |

Tidak ada data kosong pada dataset ini, jadi tidak perlu ada baris yang dibuang atau diisi nilai pengganti.

Kolom skor kepuasan diubah menjadi label kelas. Skor 4 ke atas diberi label Puas, sedangkan skor di bawah 4 diberi label Tidak Puas. Batas 4 dipilih karena pada skala 1 sampai 5, nilai 4 sudah menunjukkan pengguna merasa puas, sedangkan nilai 3 masih berada di tengah. Dari aturan ini didapat 105 data Puas dan 195 data Tidak Puas. Kolom skor kepuasan sendiri tidak dipakai sebagai fitur karena kolom tersebut yang menjadi dasar pembuatan label.

## 3. Preprocessing dan Pembagian Data

Skala antarfitur pada dataset ini berbeda jauh. Biaya layanan bisa mencapai ribuan, sedangkan jarak fasilitas hanya puluhan. Jika dibiarkan, fitur berskala besar akan mendominasi perhitungan jarak pada KNN dan proses belajar pada Backpropagation. Karena itu semua fitur dinormalisasi menggunakan StandardScaler sebelum masuk ke model.

Data kemudian dibagi menjadi 240 data training (80%) dan 60 data testing (20%). Pembagian dilakukan dengan stratify agar perbandingan kelas Puas dan Tidak Puas di data training dan testing tetap sama seperti data aslinya. Nilai random_state diatur tetap supaya hasil pembagian data selalu sama setiap kode dijalankan, sehingga hasil eksperimen bisa diulang dan dicek kembali.

Selain diuji pada data testing, ketiga model juga diuji menggunakan cross validation 5-fold. Pada cara ini data dibagi menjadi lima bagian, lalu model dilatih dan diuji bergantian sebanyak lima kali. Nilai yang diambil adalah rata-rata akurasinya. Cara ini dipakai sebagai penguat karena akurasi dari satu kali pembagian data mudah naik-turun, tergantung data mana saja yang kebetulan masuk ke data testing.

## 4. Metode yang Digunakan

### 4.1 K-Nearest Neighbors (KNN)

KNN menentukan kelas data baru dari kelas mayoritas tetangga terdekatnya. Pada eksperimen ini jumlah tetangga yang dipakai adalah K = 5. Kedekatan antar data dihitung dari jarak fitur-fiturnya yang sudah dinormalisasi.

### 4.2 Naive Bayes

Naive Bayes yang dipakai adalah Gaussian Naive Bayes. Algoritma ini menghitung peluang suatu data masuk ke kelas Puas atau Tidak Puas berdasarkan sebaran nilai tiap fitur pada masing-masing kelas, dengan anggapan antarfitur saling bebas. Karena perhitungannya sederhana, algoritma ini biasanya berjalan sangat cepat.

### 4.3 Backpropagation

Backpropagation diimplementasikan menggunakan MLPClassifier, yaitu jaringan saraf tiruan dengan satu lapisan tersembunyi berisi 50 neuron. Fungsi aktivasi yang dipakai adalah ReLU dan proses belajarnya menggunakan optimizer Adam dengan batas 1.000 iterasi. Selama training, jaringan menghitung kesalahan hasil prediksi, lalu kesalahan itu dikirim balik untuk memperbarui bobot jaringan. Proses maju dan mundur inilah yang disebut backpropagation, dan diulang sampai kesalahan prediksi menjadi sekecil mungkin.

## 5. Hasil Eksperimen

Hasil perbandingan ketiga algoritma ditunjukkan pada tabel berikut. Waktu komputasi diukur dari proses training sampai prediksi selesai, diulang tiga kali, lalu diambil rata-ratanya.

| Algoritma | Akurasi Testing | Precision | Recall | F1-Score | Akurasi CV 5-Fold | Waktu Komputasi |
|---|---|---|---|---|---|---|
| KNN | 78,33% | 77,90% | 78,33% | 77,90% | 73,00% | 0,0062 detik |
| Naive Bayes | 85,00% | 85,83% | 85,00% | 85,20% | 74,00% | 0,0042 detik |
| Backpropagation | 81,67% | 81,90% | 81,67% | 81,76% | 76,67% | 0,3582 detik |

Dari 60 data testing, KNN memprediksi dengan benar 47 data, Naive Bayes 51 data, dan Backpropagation 49 data. Rincian benar dan salahnya dapat dilihat dari confusion matrix masing-masing model. Pada KNN, dari 21 data Puas hanya 13 yang terdeteksi benar, sedangkan 8 sisanya salah diprediksi sebagai Tidak Puas. Naive Bayes mendeteksi 18 data Puas dengan benar dan hanya salah pada 3 data. Backpropagation mendeteksi 16 data Puas dengan benar dan salah pada 5 data. Untuk kelas Tidak Puas, ketiga model sama-sama kuat karena jumlah datanya memang lebih banyak.

## 6. Analisis

Jika hanya melihat akurasi data testing, Naive Bayes tampak paling bagus dengan 85,00%. Namun hasil cross validation menunjukkan gambaran yang berbeda. Akurasi rata-rata Naive Bayes pada lima pembagian data hanya 74,00%, sedangkan Backpropagation mencapai 76,67% dan KNN 73,00%. Artinya, keunggulan Naive Bayes pada data testing kali ini belum tentu muncul lagi pada pembagian data yang lain, karena data testing yang dipakai hanya 60 baris. Backpropagation justru paling stabil karena akurasinya tinggi baik pada data testing maupun pada cross validation.

Dari sisi waktu komputasi, Naive Bayes adalah yang tercepat dengan 0,0042 detik, disusul KNN dengan 0,0062 detik. Backpropagation membutuhkan waktu paling lama, yaitu 0,3582 detik, karena jaringan harus memperbarui bobotnya berkali-kali selama training. Meskipun paling lama, waktu tersebut masih di bawah setengah detik sehingga tidak menjadi masalah untuk dipakai pada website.

Perlu dicatat juga bahwa jumlah kedua kelas tidak seimbang, yaitu 195 data Tidak Puas berbanding 105 data Puas. Ketidakseimbangan ini membuat model cenderung lebih mudah mengenali kelas Tidak Puas. Hal itu terlihat pada confusion matrix, di mana kesalahan prediksi paling banyak terjadi pada data Puas yang diprediksi sebagai Tidak Puas.

## 7. Kesimpulan

Berdasarkan akurasi cross validation yang paling tinggi dan hasil data testing yang juga tinggi, model terbaik untuk klasifikasi kepuasan layanan adalah **Backpropagation** dengan akurasi testing 81,67% dan akurasi cross validation 76,67%. Model ini kemudian dilatih ulang menggunakan seluruh 300 data dan disimpan sebagai file `model_terbaik.pkl` untuk digunakan pada menu Prediksi di website. Keterangan urutan fitur dan aturan labelnya disimpan pada file `model_terbaik_info.json` agar proses integrasi ke website tidak salah urutan input.

## 8. Penjelasan Kode

Source code eksperimen terdapat pada file `klasifikasi_layanan.py` di folder `klasifikasi`. Berikut penjelasan kodenya mulai dari persiapan data, masing-masing algoritma, sampai hasil dan penyimpanan model terbaik.

### 8.1 Persiapan Data

Kode membaca dataset layanan dari folder `dataset` pada repo, memeriksa data kosong, lalu membuat label dari skor kepuasan. Lima kolom fitur dipisahkan dari label, kemudian data dibagi menjadi 80% training dan 20% testing.

```python
df = pd.read_csv(path_dataset)

# Membuat target dari skor kepuasan.
df["label"] = df["skor_kepuasan_1_5"].apply(
    lambda skor: "Puas" if skor >= 4 else "Tidak Puas"
)

X = df[FITUR]   # lima kolom fitur
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

Parameter `stratify=y` menjaga perbandingan kelas Puas dan Tidak Puas di data training dan testing tetap sama seperti data aslinya, sedangkan `random_state=42` membuat hasil pembagian selalu sama setiap kode dijalankan. Hasilnya adalah 240 data training dan 60 data testing, dengan 21 data Puas dan 39 data Tidak Puas pada data testing.

Ketiga model dibuat dalam bentuk pipeline yang didahului `StandardScaler`, supaya skala fitur menjadi seragam sebelum masuk ke algoritma. Dengan pipeline, proses normalisasi selalu ikut berjalan, termasuk nanti saat model dipakai di website.

### 8.2 KNN

```python
"KNN": Pipeline(
    [
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5)),
    ]
),
```

`KNeighborsClassifier(n_neighbors=5)` berarti kelas data testing ditentukan dari lima data training yang jaraknya paling dekat. Karena fitur sudah dinormalisasi oleh `StandardScaler`, fitur berskala besar seperti biaya layanan tidak mendominasi perhitungan jarak. Hasil KNN adalah akurasi testing 78,33% (47 dari 60 data benar), akurasi cross validation 73,00%, dan waktu komputasi 0,0062 detik. Kelemahannya terlihat pada confusion matrix: dari 21 data Puas, hanya 13 yang terdeteksi benar, sedangkan 8 sisanya salah diprediksi sebagai Tidak Puas. Hal ini wajar karena jumlah data Tidak Puas jauh lebih banyak, sehingga tetangga terdekat suatu data lebih sering berasal dari kelas tersebut.

### 8.3 Naive Bayes

```python
"Naive Bayes": Pipeline(
    [
        ("scaler", StandardScaler()),
        ("model", GaussianNB()),
    ]
),
```

`GaussianNB` adalah Naive Bayes untuk fitur berupa angka. Model ini menghitung rata-rata dan sebaran tiap fitur pada kelas Puas dan Tidak Puas, lalu memakai perhitungan peluang untuk menentukan kelas yang paling mungkin, dengan anggapan antarfitur saling bebas. Hasilnya adalah akurasi testing tertinggi, yaitu 85,00% (51 dari 60 data benar), dengan waktu komputasi tercepat 0,0042 detik karena perhitungannya sederhana. Namun akurasi cross validation-nya hanya 74,00%, lebih rendah dari Backpropagation. Artinya keunggulan Naive Bayes pada satu kali pembagian data testing ini belum tentu terulang pada pembagian data yang lain.

### 8.4 Backpropagation

```python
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
```

`MLPClassifier` adalah jaringan saraf tiruan yang dilatih dengan backpropagation. Parameter `hidden_layer_sizes=(50,)` berarti jaringan memiliki satu lapisan tersembunyi berisi 50 neuron, sehingga susunan jaringannya adalah 5 neuron input sesuai jumlah fitur, 50 neuron tersembunyi, dan 2 neuron output sesuai jumlah kelas. Fungsi aktivasi ReLU dipakai pada lapisan tersembunyi, optimizer Adam mengatur pembaruan bobot, dan `max_iter=1000` adalah batas maksimum putaran training. Selama training, jaringan menghitung kesalahan prediksi, mengirim kesalahan itu balik untuk memperbarui bobot, dan mengulang proses tersebut sampai kesalahannya kecil.

Hasil Backpropagation adalah akurasi testing 81,67% (49 dari 60 data benar) dan akurasi cross validation tertinggi, yaitu 76,67%. Waktu komputasinya paling lama, 0,3582 detik, karena bobot jaringan harus diperbarui berkali-kali. Meskipun paling lama, waktu tersebut masih di bawah setengah detik.

### 8.5 Evaluasi dan Penyimpanan Model Terbaik

Setiap model dilatih dan diuji dengan cara yang sama. Waktu komputasi diukur dari training sampai prediksi, diulang tiga kali, lalu diambil rata-ratanya. Selain akurasi, dihitung juga precision, recall, F1-score, dan confusion matrix.

```python
mulai = time.perf_counter()
model.fit(X_train, y_train)
prediksi = model.predict(X_test)
waktu = time.perf_counter() - mulai

akurasi = accuracy_score(y_test, prediksi)
matriks = confusion_matrix(y_test, prediksi, labels=["Puas", "Tidak Puas"])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
skor_cv = cross_val_score(model, X, y, cv=cv)
```

Hasil ketiga algoritma dirangkum pada tabel perbandingan di bagian 5 dan disimpan ke file `hasil_perbandingan.csv`. Model terbaik dipilih dari akurasi cross validation tertinggi, yaitu Backpropagation, karena pengujian pada lima pembagian data yang berbeda memberikan gambaran kemampuan model yang lebih stabil daripada satu kali data testing.

```python
terbaik = max(
    hasil, key=lambda b: (b["akurasi_cv_5fold"], b["akurasi_testing"])
)

model_final = buat_model()[terbaik["algoritma"]]
model_final.fit(X, y)   # dilatih ulang dengan seluruh 300 data
with open(FOLDER_INI / "model_terbaik.pkl", "wb") as file_model:
    pickle.dump(model_final, file_model)
```

Model terbaik dilatih ulang memakai seluruh 300 data agar website memakai model yang belajar dari data terbanyak, lalu disimpan sebagai `model_terbaik.pkl`. Keterangan nama algoritma, urutan fitur, dan aturan labelnya disimpan pada `model_terbaik_info.json` agar integrasi ke website tidak salah urutan input.

Library yang dibutuhkan tertulis pada file `requirements.txt`, yaitu pandas, scikit-learn versi 1.10.0, dan openpyxl. Versi scikit-learn ditulis tetap karena file model dibuat dengan versi tersebut, sehingga website sebaiknya memakai versi yang sama agar tidak muncul peringatan perbedaan versi. Kode dijalankan dengan perintah `python klasifikasi_layanan.py` dari dalam folder `klasifikasi`.
