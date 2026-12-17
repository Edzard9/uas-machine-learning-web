# Portofolio Individu — Afandi

## Identitas

- Nama: Ahmad Affandi Dwi Andoko
- NPM: 2413020198
- Kelas: 3D
- Kelompok: 6
- Tugas: UAS Machine Learning Berbasis Web
- Bagian yang dikerjakan: Klasifikasi

## Peran dalam Kelompok

Pada tugas kelompok ini saya mengerjakan bagian klasifikasi. Tugas saya adalah menjalankan tiga algoritma klasifikasi pada dataset layanan, membandingkan hasilnya, menentukan model terbaik untuk dipakai di website, dan menulis Bab Klasifikasi untuk laporan kelompok. Bagian clustering dan website dikerjakan Tony, sedangkan penggabungan laporan kelompok dikerjakan Risky.

## Proses Pengerjaan

Pengerjaan saya mulai dari mempelajari dataset layanan yang berisi 300 baris data. Dataset ini memiliki lima kolom fitur, yaitu jumlah kunjungan per tahun, waktu tunggu, biaya layanan, jarak fasilitas, dan jenis layanan yang digunakan, ditambah satu kolom skor kepuasan berskala 1 sampai 5. Saya memeriksa data kosong dan ternyata tidak ada kolom yang kosong, sehingga dataset bisa langsung dipakai.

Langkah berikutnya adalah membuat label kelas dari skor kepuasan. Skor 4 ke atas saya beri label Puas dan skor di bawah 4 saya beri label Tidak Puas, sehingga diperoleh 105 data Puas dan 195 data Tidak Puas. Kolom skor kepuasan tidak saya jadikan fitur karena kolom itu yang menjadi dasar label.

Setelah itu saya menulis kode Python menggunakan library pandas dan scikit-learn. Di dalam kode, data dibagi menjadi 240 data training dan 60 data testing dengan stratify agar perbandingan kedua kelas tetap terjaga. Semua fitur saya normalisasi dengan StandardScaler karena skala antarfitur berbeda jauh, misalnya biaya layanan sampai ribuan sedangkan jarak hanya puluhan. Tanpa normalisasi, fitur berskala besar akan mendominasi perhitungan, terutama pada KNN yang bekerja berdasarkan jarak.

Tiga algoritma yang saya jalankan adalah KNN dengan K = 5, Gaussian Naive Bayes, dan Backpropagation menggunakan MLPClassifier dengan satu lapisan tersembunyi berisi 50 neuron. Setiap model saya ukur akurasi, precision, recall, F1-score, confusion matrix, dan waktu komputasinya. Waktu komputasi saya ukur tiga kali lalu saya ambil rata-ratanya supaya hasilnya lebih stabil. Selain pengujian pada data testing, saya juga menjalankan cross validation 5-fold untuk memastikan hasil perbandingannya tidak hanya bergantung pada satu kali pembagian data.

## Hasil yang Diperoleh

| Algoritma | Akurasi Testing | Akurasi CV 5-Fold | Waktu Komputasi |
|---|---|---|---|
| KNN | 78,33% | 73,00% | 0,0062 detik |
| Naive Bayes | 85,00% | 74,00% | 0,0042 detik |
| Backpropagation | 81,67% | 76,67% | 0,3582 detik |

Dari hasil tersebut, model terbaik yang saya pilih adalah Backpropagation. Alasannya, akurasi cross validation-nya paling tinggi sehingga hasilnya paling stabil pada lima pembagian data yang berbeda. Naive Bayes memang memperoleh akurasi tertinggi pada data testing, tetapi nilai cross validation-nya lebih rendah, sehingga keunggulannya belum tentu terulang pada pembagian data lain. Waktu komputasi Backpropagation memang paling lama, tetapi masih di bawah setengah detik sehingga tetap layak dipakai di website.

Model Backpropagation tersebut kemudian saya latih ulang menggunakan seluruh 300 data dan saya simpan sebagai file `model_terbaik.pkl`. File ini beserta keterangan urutan fiturnya pada `model_terbaik_info.json` saya serahkan untuk diintegrasikan Tony ke menu Prediksi pada website. Selain kode dan model, saya juga menulis Bab Klasifikasi yang berisi penjelasan dataset, metode, hasil eksperimen, analisis, dan kesimpulan, untuk digabungkan Risky ke laporan kelompok.

## Kendala dan Penyelesaian

Kendala pertama adalah menentukan batas label Puas dan Tidak Puas dari skor kepuasan, karena dataset tidak menyediakan label secara langsung. Saya menyelesaikannya dengan memakai batas skor 4, karena pada skala 1 sampai 5 nilai 4 sudah menunjukkan rasa puas, sedangkan nilai 3 masih berada di tengah.

Kendala kedua adalah perbedaan skala antarfitur yang sangat jauh. Kendala ini saya selesaikan dengan normalisasi StandardScaler yang dimasukkan ke dalam pipeline setiap model, sehingga proses normalisasi selalu ikut berjalan saat model dipakai.

Kendala ketiga adalah hasil Naive Bayes yang terlihat paling bagus pada data testing, padahal belum tentu paling baik secara keseluruhan. Saya menyelesaikannya dengan menambahkan pengujian cross validation 5-fold sebagai dasar pemilihan model terbaik, bukan hanya melihat satu kali akurasi testing.

## Bukti Pekerjaan

Pekerjaan saya tersimpan di repo kelompok pada folder `klasifikasi`, yang berisi:

- `klasifikasi_layanan.py` — source code perbandingan tiga algoritma klasifikasi.
- `hasil_perbandingan.csv` — tabel hasil akurasi dan waktu komputasi.
- `bab_klasifikasi.md` — Bab Klasifikasi untuk laporan kelompok.
- `model_terbaik.pkl` — model Backpropagation terbaik untuk website.
- `model_terbaik_info.json` — keterangan model dan urutan fitur.
- `README.md` dan `requirements.txt` — penjelasan folder dan daftar library.

Sesuai panduan tugas, pemakaian AI atau agent AI diperbolehkan. Saya menggunakannya sebagai alat bantu pengerjaan, kemudian memeriksa kembali hasilnya dengan menjalankan kode dan mencocokkan angka akurasi serta isi tabel sebelum dikumpulkan.

## Portofolio Machine Learning Sebelumnya

Selain UAS ini, pekerjaan Machine Learning yang sudah pernah saya lakukan selama perkuliahan, baik perhitungan manual di Excel maupun implementasi dengan Python, adalah sebagai berikut.

1. **Naive Bayes manual untuk seleksi beasiswa.** Saya mengerjakan perhitungan Naive Bayes di Excel pada kasus seleksi beasiswa atas nama Dewi Lestari, mulai dari peluang awal tiap kelas, peluang tiap atribut, sampai peluang akhir. Hasilnya, Dewi Lestari diprediksi DITERIMA dengan keyakinan 93,41%, berbanding 6,59% untuk DITOLAK. Dari tugas ini saya memahami bahwa satu atribut yang lemah, seperti IPK kategori Sedang, masih bisa tertutup oleh atribut lain yang kuat, seperti kondisi ekonomi Kurang Mampu dan keaktifan organisasi Aktif.
2. **K-Means manual di Excel.** Saya mengerjakan clustering dengan menghitung jarak tiap data ke centroid, mengelompokkan data ke centroid terdekat, lalu menghitung centroid baru dari rata-rata anggota kelompoknya. Pada iterasi pertama terbentuk centroid baru (2,2) dan (7,7), dan pada iterasi kedua pengelompokannya sudah tidak berubah sehingga dinyatakan konvergen. Dari tugas ini saya memahami bahwa K-Means berhenti ketika anggota kelompok dan centroid-nya sudah tetap.
3. **Latihan KNN dan K-Means untuk persiapan UTS.** Saya mengerjakan kasus credit scoring dengan KNN dan K-Means menggunakan rumus Excel. Pada bagian KNN dengan K = 4, hasil voting tetangga terdekat seri 2 berbanding 2, sehingga keputusan diambil dengan Inverse Distance Weighting dan hasilnya kelas MACET. Pada bagian K-Means, pengelompokan konvergen pada iterasi kedua. Dari latihan ini saya belajar bahwa hasil voting KNN bisa seri dan perlu aturan penentu tambahan, serta pentingnya normalisasi karena skala antarfitur berbeda jauh.
4. **Implementasi empat algoritma dengan Python.** Saya mengimplementasikan Regresi, KNN, K-Means, dan Naive Bayes menggunakan scikit-learn dengan urutan kerja yang sama: input data, memisahkan atribut dan label, memisahkan data training dan testing, inisialisasi algoritma, prediksi pada data uji, lalu menghitung akurasi. Hasilnya, Regresi memperoleh R2 sebesar 1,00, KNN memperoleh akurasi 1,00, K-Means membentuk 2 cluster dengan inertia 39,19, dan Naive Bayes memperoleh akurasi 0,67. Perhitungan yang sama juga saya buat versi manualnya di Excel untuk membandingkan hasil perhitungan tangan dengan hasil program.
5. **Backpropagation manual di Excel.** Saya mengerjakan jaringan saraf 2-3-1 dengan fungsi aktivasi sigmoid dan learning rate 0,02, menghitung proses maju, kesalahan, dan pembaruan bobot epoch demi epoch. Nilai MSE awal sebesar 0,2185 dan baru turun di bawah 0,20 pada epoch ke-49. Dari tugas ini saya memahami peran learning rate: nilai yang terlalu kecil membuat penurunan kesalahan berjalan sangat lambat, sehingga membutuhkan banyak epoch.
6. **Klasifikasi pada UAS ini.** Sebagai penutup, pada UAS saya membandingkan KNN, Naive Bayes, dan Backpropagation pada dataset layanan berisi 300 data, lengkap dengan tabel akurasi dan waktu komputasi, pengujian cross validation, dan penyimpanan model terbaik untuk diterapkan pada website kelompok.

## Refleksi

Dari pengerjaan ini saya belajar bahwa memilih model terbaik tidak cukup hanya melihat akurasi tertinggi pada satu kali pengujian. Jumlah data testing yang kecil membuat akurasi mudah berubah, sehingga pengujian berulang seperti cross validation memberikan gambaran yang lebih jujur tentang kemampuan model. Saya juga belajar bahwa preprocessing, terutama normalisasi skala fitur, berpengaruh besar pada algoritma berbasis jarak dan jaringan saraf. Terakhir, saya memahami alur kerja kelompok berbasis GitHub, yaitu setiap anggota mengerjakan dan mengumpulkan bagiannya di folder masing-masing, lalu hasilnya digabungkan menjadi satu laporan dan satu aplikasi website.
