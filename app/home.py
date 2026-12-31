# Halaman Beranda, isinya penjelasan stunting dan Tentang Kita

import streamlit as st

# sumber fakta di halaman ini
WHO = "https://www.who.int/news-room/fact-sheets/detail/malnutrition"
SSGI = "https://www.kemkes.go.id/id/ssgi-2024-prevalensi-stunting-nasional-turun-menjadi-198"
SDG = "https://sdgs.un.org/goals/goal2"

# isi bagian Tentang Kita, (pertanyaan, jawaban)
ABOUT = [
    (
        "Apa itu StunCare?",
        "StunCare adalah aplikasi penelitian skripsi yang menyusun kombinasi bahan makanan untuk 1 hari bagi balita "
        "usia 12–59 bulan.",
    ),
    (
        "Apa tujuan StunCare dibuat?",
        "Tujuannya membantu orang tua menemukan menu dengan biaya paling rendah yang tetap memenuhi kebutuhan gizi "
        "anak, sebagai salah satu upaya mencegah stunting.",
    ),
    (
        "Bagaimana cara StunCare menyusun menu harian?",
        "Kamu mengisi umur anak dan anggaran per hari. StunCare lalu mencari kombinasi bahan makanan yang paling "
        "murah, dengan syarat gizinya memenuhi AKG Permenkes 28/2019 dan tidak melewati batas atas asupan. "
        "Pencariannya memakai metode optimasi matematis (MILP).",
    ),
    (
        "Bagaimana hubungan StunCare dengan SDG?",
        "StunCare sejalan dengan **SDG 2, Tanpa Kelaparan**, terutama **target 2.2**, yaitu mengakhiri segala bentuk "
        "malnutrisi pada 2030, termasuk stunting pada anak di bawah 5 tahun. Peran StunCare ada di perencanaan makan "
        "harian, yaitu membantu keluarga memilih bahan makanan yang bergizi dan terjangkau.\n\n"
        f"Sumber: [PBB, Goal 2]({SDG})",
    ),
    (
        "Dari mana data gizi dan harga di StunCare berasal?",
        "Data gizi memakai TKPI 2020. Kalau datanya diperbarui, hasilnya bisa berubah. Harga diambil dari e-commerce "
        "pada November–Desember 2026, jadi biaya sebenarnya bisa berbeda. Garam dan bumbu tidak ikut dihitung.",
    ),
    (
        "Apakah hasil StunCare bisa menggantikan saran dokter?",
        "Tidak. StunCare adalah alat bantu pencegahan stunting untuk penelitian, bukan alat diagnosis atau terapi. "
        "Hasilnya adalah perkiraan, bukan saran medis, dan belum divalidasi oleh ahli gizi. Tetap konsultasikan "
        "kebutuhan gizi anak ke dokter atau ahli gizi.",
    ),
]

# tombol ke halaman pembuat menu
def menu_button(key):
    if st.button("Buat menu sekarang", key=key, icon=":material/restaurant_menu:", type="primary"):
        st.switch_page("menu.py")

# ==== Pembuka ====

left, right = st.columns([3, 2], gap="large", vertical_alignment="center")
with left:
    st.title("StunCare")
    st.markdown(
        "Bantu susun bahan makanan harian balita usia 12–59 bulan yang gizinya cukup, dengan biaya serendah mungkin."
    )
    menu_button("menu_atas")
with right:
    st.metric("Balita stunting di Indonesia, 2024", "19,8 %", border=True)
    st.caption(f"Sumber: [Kemenkes, SSGI 2024]({SSGI})")

# keunggulan singkat
gizi, biaya, pola = st.columns(3)
with gizi.container(border=True, height="stretch"):
    st.markdown("#### :material/nutrition: Gizi cukup")
    st.markdown("Menu disusun supaya memenuhi AKG Permenkes 28/2019 dan tidak melewati batas atas asupan.")
with biaya.container(border=True, height="stretch"):
    st.markdown("#### :material/payments: Sesuai anggaran")
    st.markdown(
        "Kalau anggaran belum cukup, StunCare memberi menu terbaik dalam anggaran dan menunjukkan kekurangannya."
    )
with pola.container(border=True, height="stretch"):
    st.markdown("#### :material/restaurant: Siap dipakai")
    st.markdown("Hasilnya berupa 3 makan utama, 2 selingan buah, dan daftar belanja.")

# ==== Latar belakang ====

st.header("Latar belakang", divider="gray")
st.markdown(
    "Survei Status Gizi Indonesia (SSGI) 2024 mencatat 19,8 % balita di Indonesia mengalami stunting, turun dari "
    "21,5 % pada 2023. Pemerintah menargetkan angkanya turun menjadi 14,2 % pada 2029.\n\n"
    "Prevalensinya jauh lebih tinggi pada kelompok berpendapatan sangat rendah. Karena itu, StunCare mencari menu yang "
    "gizinya cukup dan juga semurah mungkin."
)
st.caption(f"Sumber: [Kemenkes, SSGI 2024]({SSGI})")

# ==== Apa itu stunting ====

st.header("Apa itu stunting?", divider="gray")
st.markdown(
    "Stunting adalah kondisi saat tinggi badan anak terlalu pendek untuk umurnya, akibat kekurangan gizi yang "
    "berlangsung lama atau berulang."
)
sebab, dampak = st.columns(2)
with sebab.container(border=True, height="stretch"):
    st.markdown("#### :material/search: Penyebab")
    st.markdown(
        "Biasanya berkaitan dengan kondisi sosial ekonomi yang kurang baik, kesehatan dan gizi ibu, anak yang sering "
        "sakit, serta pemberian makan dan pengasuhan yang kurang tepat di awal kehidupan."
    )
with dampak.container(border=True, height="stretch"):
    st.markdown("#### :material/child_care: Dampak")
    st.markdown("Anak terhambat mencapai potensi terbaiknya, baik pertumbuhan fisik maupun kemampuan berpikirnya.")
st.caption(f"Sumber: [WHO, Malnutrition]({WHO})")

# ==== Tentang Kita, satu expander per pertanyaan ====

st.header("Tentang Kita", divider="gray")
for tanya, jawab in ABOUT:
    with st.expander(tanya, icon=":material/help:"):
        st.markdown(jawab)

menu_button("menu_bawah")
