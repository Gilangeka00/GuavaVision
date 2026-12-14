# GuavaVision — Streamlit Deployment

Aplikasi klasifikasi penyakit daun jambu biji menggunakan model PyTorch EfficientNet-B0 dari notebook training.

## 1. File yang harus disiapkan

- `app.py` — antarmuka upload gambar dan inferensi.
- `requirements.txt` — library Python untuk aplikasi.
- `model/guava_effnetb0_inference.pth` — checkpoint inferensi dari Tahap 8 notebook.
- `.streamlit/config.toml` — konfigurasi tampilan dan batas ukuran upload.

**Dataset tidak perlu diunggah.** Aplikasi hanya menggunakan model yang sudah dilatih.

## 2. Ambil file model dari Google Colab

Jalankan notebook sampai Tahap 8.3. Notebook menyimpan model inferensi dengan nama:

`guava_effnetb0_inference.pth`

File berada di Google Drive pada folder output yang ditetapkan oleh `OUTPUT_DIR` (default notebook: `MyDrive/DS/Guava_EfficientNetB0/`). Unduh file tersebut ke komputer, kemudian letakkan di folder `model/` dalam proyek ini.

Struktur akhir:

```text
GuavaVision_Streamlit_Deploy/
├── app.py
├── requirements.txt
├── README.md
├── .gitattributes
├── .gitignore
├── .streamlit/
│   └── config.toml
└── model/
    └── guava_effnetb0_inference.pth
```

## 3. Uji aplikasi di komputer (opsional, disarankan)

Gunakan Python 3.12 agar sejalan dengan pilihan awal deployment Community Cloud.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Browser akan membuka aplikasi lokal. Coba unggah satu gambar untuk memastikan model berhasil dimuat dan prediksi berjalan.

## 4. Upload proyek ke GitHub

1. Buat repository baru di GitHub, misalnya `GuavaVision`.
2. Jadikan repository **Public** bila aplikasi memang ingin dapat diakses publik.
3. Pasang Git dan Git LFS di komputer jika belum tersedia.
4. Buka terminal pada folder proyek ini, lalu jalankan:

```bash
git lfs install
git init
git add .
git commit -m "Initial GuavaVision Streamlit app"
git branch -M main
git remote add origin https://github.com/USERNAME/GuavaVision.git
git push -u origin main
```

Ganti `USERNAME` dengan username GitHub Anda. File `.gitattributes` sudah mengatur file `.pth` di folder `model/` menggunakan Git LFS. Jika Git LFS belum terpasang, instal terlebih dahulu sebelum `git add` dan `git push`.

## 5. Deploy ke Streamlit Community Cloud

1. Buka <https://share.streamlit.io/>.
2. Masuk menggunakan akun GitHub dan berikan izin akses repository.
3. Klik **Create app**.
4. Pilih repository `USERNAME/GuavaVision`.
5. Branch: `main`.
6. Main file path: `app.py`.
7. Pada **Advanced settings**, pilih Python **3.12**.
8. Klik **Deploy**.

Streamlit akan memasang dependency dari `requirements.txt`, kemudian menjalankan `app.py`. Setelah berhasil, aplikasi memperoleh alamat publik dengan domain `streamlit.app`.

## 6. Cara memperbarui aplikasi

Jika kode atau file model diperbarui, commit dan push perubahan ke branch `main`. Streamlit Community Cloud akan mendeteksi perubahan repository dan memperbarui aplikasi.

## Catatan teknis

- Model harus berasal dari checkpoint `guava_effnetb0_inference.pth` yang disimpan oleh notebook, bukan checkpoint final optimizer.
- Preprocessing inferensi mengikuti notebook: EXIF transpose, RGB, resize 224×224, `ToTensor`, lalu normalisasi mean `[0.485, 0.456, 0.406]` dan std `[0.229, 0.224, 0.225]` yang juga dibaca dari checkpoint.
- Aplikasi berjalan pada CPU di Community Cloud. Prediksi dapat lebih lambat daripada GPU Colab.
- Jika file model besar, Git LFS sudah disiapkan melalui `.gitattributes`. Periksa kuota penyimpanan dan bandwidth Git LFS pada akun GitHub.
- Model selalu mengeluarkan salah satu dari enam kelas. Jangan menganggap prediksi untuk gambar selain daun jambu biji sebagai hasil yang valid.
