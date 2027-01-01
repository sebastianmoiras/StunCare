# StunCare

StunCare adalah aplikasi rekomendasi bahan makanan harian untuk balita usia 12–59 bulan sebagai alat bantu
pencegahan stunting. Menu disusun dengan biaya bahan serendah mungkin, memenuhi Angka Kecukupan Gizi (AKG)
Permenkes 28/2019, tidak melampaui batas atas asupan (UL), dan mengikuti pola tiga kali makan utama serta dua kali
selingan buah. Repositori ini merupakan bagian dari skripsi program Data Science.

Aplikasi ini merupakan proof of concept dan belum divalidasi oleh ahli gizi.

## Isi repositori

| Folder / file | Isi |
|---|---|
| `app/` | Aplikasi Streamlit (`streamlit_app.py`, halaman `home.py`, `menu.py`, dan `evaluasi.py`), model optimasi (`model.py`), dan pengujian (`tests/`) |
| `data/` | Data TKPI 2020: data gizi mentah dan data bersih berlabel harga |
| `notebooks/stuncare_skripsi.ipynb` | Notebook skripsi: pra-pemrosesan, model, eksperimen MILP/GA/BPSO/PSO, dan analisis hasil |
| `notebooks/output/app/` | Data model yang dibaca aplikasi, diekspor dari notebook |
| `notebooks/output/skripsi/` | Tabel hasil eksperimen yang dilaporkan pada skripsi, dibaca juga oleh halaman Model Evaluation |
| `requirements.txt` | Dependensi aplikasi (dipakai Streamlit Community Cloud) |
| `requirements-dev.txt` | Lingkungan lengkap untuk menjalankan notebook dan pengujian |

## Menjalankan aplikasi

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Perintah dijalankan dari root repositori dengan Python 3.12.

## Menjalankan notebook dan pengujian

```
pip install -r requirements-dev.txt
python -m pytest app/tests
```

## Metode

Model utama adalah Mixed Integer Linear Programming (MILP) dengan solver HiGHS, yang menghasilkan solusi optimal
terbukti dan digunakan sebagai acuan. Sebagai pembanding, digunakan tiga metaheuristik, yaitu Genetic Algorithm
(GA), Binary Particle Swarm Optimization (BPSO), dan Particle Swarm Optimization (PSO). Rincian batasan, data,
dan keterbatasan model dijelaskan pada notebook.

## Sumber data

- Tabel Komposisi Pangan Indonesia (TKPI) 2020, Kementerian Kesehatan RI.
- Harga bahan: median harga listing e-commerce (Tokopedia, Astro, Shopee, dll), November–Desember 2026.
- AKG: Peraturan Menteri Kesehatan Nomor 28 Tahun 2019.
