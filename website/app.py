"""Website prediksi kelulusan mahasiswa, model Backpropagation."""
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)
with open("model_kelulusan.pkl", "rb") as f:
    paket = pickle.load(f)
model, scaler, fitur = paket["model"], paket["scaler"], paket["fitur"]

LABEL = {
    "jam_belajar_per_hari": "Jam belajar per hari",
    "kehadiran_persen": "Kehadiran (%)",
    "nilai_tugas": "Nilai tugas",
    "nilai_kuis": "Nilai kuis",
    "nilai_uts": "Nilai UTS",
    "nilai_uas": "Nilai UAS",
    "aktivitas_organisasi": "Aktivitas organisasi (0-5)",
    "waktu_tidur_jam": "Waktu tidur (jam)",
}

@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    if request.method == "POST":
        nilai = [[float(request.form[c]) for c in fitur]]
        prediksi = model.predict(scaler.transform(nilai))[0]
        peluang = model.predict_proba(scaler.transform(nilai))[0]
        hasil = {"prediksi": prediksi, "peluang": round(float(max(peluang)) * 100, 1)}
    return render_template("index.html", fitur=fitur, label=LABEL, hasil=hasil)

if __name__ == "__main__":
    app.run(debug=True)
