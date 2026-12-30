# Tampilan aplikasi StunCare
# Jalankan dari root repo: streamlit run app/streamlit_app.py

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model as M

st.set_page_config(page_title="StunCare", layout="wide")

FOODS = M.FOODS.set_index("kode")

ALGOS = {
    "MILP (optimal terbukti, disarankan)": "milp",
    "GA (terbaik di antara metaheuristik)": "ga",
    "BPSO": "bpso",
    "PSO": "pso",
}

SLOT_LABEL = {
    "pagi": "Makan pagi",
    "selingan pagi": "Selingan pagi",
    "siang": "Makan siang",
    "selingan sore": "Selingan sore",
    "malam": "Makan malam",
}

# format angka Indonesia, contoh 1.544,4
def num(x):
    return f"{x:,.1f}".replace(",", "#").replace(".", ",").replace("#", ".")

# % AKG menu yang gizinya kurang, mentok di 99,9 supaya pembulatan gak jadi 100,0
def short_pct(x):
    return f"{num(min(x, 99.9))} %"

# nama bahan di pilihan, contoh Bayam, segar (sayur)
def food_label(kode):
    bagian = M.PART_LABEL[FOODS.at[kode, "posisi"]]
    return f"{FOODS.at[kode, 'nama_bahan']} ({bagian.lower()})"

# hasil disimpan di cache supaya input yang sama gak dihitung ulang
@st.cache_data(show_spinner=False)
def make_menus(**pilihan):
    return M.alternatives(**pilihan)

# ==== Input di sidebar ====

with st.sidebar:
    months = st.slider("Umur anak (bulan)", 12, 59, 24)
    age = M.age_group(months)
    st.caption(f"Kelompok AKG: {age} tahun (Permenkes 28/2019)")

    budget = st.number_input(
        "Anggaran per hari (Rp, bahan + minyak goreng)",
        min_value=1_000,
        max_value=200_000,
        value=None,
        step=1_000,
        placeholder="contoh: 20000",
    )
    n_menus = st.number_input(
        "Jumlah menu maksimal",
        min_value=1,
        max_value=50,
        value=M.MAX_MENUS,
        help="Menu ditambah selama masih ada bahan baru yang muat dalam anggaran, sampai batas ini. "
             "Satu menu butuh sekitar 6 detik.",
    )
    st.caption(f"Perkiraan waktu hitung: sekitar {max(1, round(n_menus * 6 / 60))} menit.")

    go = st.button("Buat menu", type="primary", width="stretch", disabled=budget is None)
    if budget is None:
        st.caption("Isi anggaran dulu untuk membuat menu.")
    else:
        st.caption(
            "Kalau anggaran cukup, menu pertama adalah menu termurah yang memenuhi AKG dan menu berikutnya menjadi "
            "variasi. Kalau anggaran kurang, yang ditampilkan adalah menu dengan pemenuhan gizi terbaik."
        )

    with st.expander("Preferensi bahan"):
        codes = list(M.FOODS.sort_values(["posisi", "nama_bahan"])["kode"])
        must = st.multiselect("Wajib ada", codes, format_func=food_label, placeholder="Pilih bahan…")
        avoid = st.multiselect(
            "Hindari (alergi / tidak suka / tidak tersedia)",
            [c for c in codes if c not in must],
            format_func=food_label,
            placeholder="Pilih bahan…",
        )

    with st.expander("Aturan variasi"):
        differ = st.multiselect(
            "Antar menu alternatif, bagian ini sebisa mungkin berbeda",
            list(M.PART_LABEL),
            M.DIFFER_DEFAULT,
            format_func=M.PART_LABEL.get,
            placeholder="Pilih bagian…",
            help="Menu berikutnya memakai sesedikit mungkin bahan bagian ini yang sudah muncul, lalu yang termurah, "
                 "dan tetap dalam anggaran. Makanan pokok boleh sama.",
        )
        once = st.multiselect(
            "Dalam 1 hari, bahan bagian ini juga tidak boleh diulang",
            [p for p in M.PART_LABEL if p not in M.NO_REPEAT_POSITIONS],
            format_func=M.PART_LABEL.get,
            placeholder="Pilih bagian…",
            help="Lauk, sayur, dan buah sudah pasti tidak diulang dalam 1 hari. Di sini bisa ditambah makanan pokok, "
                 "tapi biayanya bisa naik.",
        )

    with st.expander("Pengaturan lanjutan (untuk penguji)"):
        algo = ALGOS[st.selectbox("Metode", list(ALGOS))]
        evals = f"{M.MAX_EVALS:,}".replace(",", ".")
        seed = 0
        if algo != "milp":
            st.caption(
                f"{evals} evaluasi, parameter hasil tuning skripsi (#5.5). Wajib-ada hanya dijamin oleh MILP. Kalau "
                "anggaran kurang, metode ini mencari menu dalam anggaran dengan kekurangan gizi sekecil mungkin. "
                "Kalau tidak menemukan menu, aplikasi menampilkan hasil MILP dengan keterangan."
            )
            seed = st.number_input(
                "Seed angka acak",
                min_value=0,
                max_value=10_000,
                value=0,
                help="Bawaan 0, ditetapkan sebelum melihat hasil. Mengganti seed hanya menunjukkan variasi "
                     "antar-run, bukan cara mencari menu yang lebih baik.",
            )

# ==== Judul dan penjelasan ====

st.title("StunCare")
st.markdown(
    "Aplikasi ini menyusun rekomendasi bahan makanan harian untuk balita usia 12–59 bulan dengan biaya bahan serendah "
    "mungkin. Menu disusun supaya memenuhi AKG Permenkes 28/2019, tidak melewati batas atas asupan (UL), dan mengikuti "
    "pola tiga kali makan utama serta dua kali selingan buah."
)
st.info(
    "Aplikasi ini alat bantu pencegahan stunting, bukan alat diagnosis atau terapi. Menu dihitung dari data TKPI 2020 "
    "dan harga marketplace (November–Desember 2026), dan belum divalidasi oleh ahli gizi."
)

# selisih biaya tiap metode dari MILP di eksperimen skripsi, contoh 5,1-5,8 %
# diambil median per umur dari run yang berhasil
runs = pd.read_csv(M.APP_DATA.parent / "skripsi" / "compare_runs.csv")
median = runs[runs["feasible"]].groupby(["algo", "umur"])["selisih_MILP_pct"].median()
selisih = {a: f"{num(median[a].min())}-{num(median[a].max())} %" for a in M.RUNNERS}

with st.expander("Tentang model, sumber data, dan keterbatasan"):
    st.markdown(f"""
Model

Model yang dipakai sama dengan model di skripsi, yaitu mencari menu 1 hari dengan biaya bahan paling murah. Batasannya:
- 16 zat gizi minimal 100 % AKG Permenkes 28/2019 sesuai kelompok umur. Natrium tidak diberi batas minimum karena garam
  dan bumbu tidak dihitung.
- 7 zat gizi tidak melewati batas atas (UL), natrium tidak melewati CDRR, dan energi paling banyak
  {M.ENERGY_MAX_PCT:g} % AKG.
- Menu terdiri dari 3 makan utama (pokok, 2 lauk hewani yang berbeda jenis, lauk nabati, dan sayur) dan 2 selingan buah.
- Porsi minimum 50 g pokok, 30 g lauk hewani, 25 g lauk nabati, 30 g sayur, dan 50 g buah, dengan kelipatan 5 g.
- Total lauk hewani minimal sama dengan lauk nabati. Lauk, sayur, dan buah tidak diulang dalam 1 hari.
- Minyak goreng 5 g per makan utama (15 g per hari). Gizi dan biayanya ikut dihitung.

Data

Data berisi {len(FOODS)} bahan mentah dari TKPI 2020. Harga adalah median harga listing e-commerce (Tokopedia, Astro,
Shopee, dll) pada November-Desember 2026, lalu dihitung ulang per gram bagian yang bisa dimakan memakai BDD dari TKPI.

Metode

MILP menghasilkan menu yang terbukti paling murah. GA, BPSO, dan PSO adalah pembanding yang dijalankan sebanyak {evals}
evaluasi. Pada eksperimen skripsi, median biaya GA {selisih["ga"]}, BPSO {selisih["bpso"]}, dan PSO {selisih["pso"]}
lebih mahal dari MILP. PSO juga tidak selalu menemukan menu yang memenuhi semua batasan.

Anggaran

Anggaran, bahan wajib, bahan yang dihindari, dan menu alternatif hanya ada di aplikasi, tidak dipakai di eksperimen.
- Kalau anggaran cukup, menu pertama adalah menu termurah dan menu berikutnya adalah variasi yang masih dalam anggaran.
- Kalau anggaran kurang, aplikasi mencari menu dengan pemenuhan gizi terbaik dalam anggaran. Batas atas dan pola menu
  tetap berlaku.

Keterbatasan

- Aplikasi ini masih proof of concept, belum divalidasi ahli gizi dan belum diuji pada anak.
- Nilai gizi yang kosong di TKPI dihitung 0, jadi asupan sebenarnya bisa lebih tinggi dari hasil perhitungan, termasuk
  untuk zat gizi yang punya batas atas. Contohnya kerang segar yang kosong di 7 zat gizi, termasuk tembaga dan seng.
- BDD telur puyuh dan kerang di TKPI tercatat 100 % walaupun dijual dengan cangkang, jadi biayanya bisa lebih murah dari
  kenyataan.
- Harga hanya dari satu periode dan bisa berbeda di tiap daerah.
- AKG yang dipakai adalah AKG per kelompok umur, bukan kebutuhan tiap anak. Kebutuhan tumbuh kejar anak stunting tidak
  dihitung.
- Perubahan gizi karena pemasakan serta garam dan bumbu tidak dihitung.
- Menu bisa berisi bahan yang jarang dimakan balita, misalnya beras menir. Bahan tersebut bisa dikeluarkan lewat pilihan
  Hindari.
- Folat, vitamin B12, vitamin D, dan iodium tidak dihitung karena tidak ada di TKPI.
- Jumlah butir telur adalah perkiraan dari berat telur tanpa cangkang.
""")

if must and algo != "milp":
    st.warning(
        "Bahan wajib hanya dijamin masuk ke menu oleh MILP. Pada metaheuristik, bahan tersebut hanya tidak dikeluarkan "
        "dari pilihan."
    )

# ==== Tampilan satu menu ====

# biaya, sisa anggaran, dan status gizi
def show_summary(r, gizi, budget):
    total = r["cost"] + M.OIL_COST
    cara = "optimal terbukti (MILP)" if r["optimal"] else "metaheuristik, belum tentu optimal"
    minyak = f"minyak goreng {M.OIL['gram_per_hari']:.0f} g {M.rp(M.OIL_COST)}"

    c1, c2, c3 = st.columns(3)
    c1.metric("Biaya per hari", M.rp(total), help=f"bahan {M.rp(r['cost'])} + {minyak}")
    c2.metric("Sisa anggaran", M.rp(budget - total))
    if r["short"]:
        bantuan = f"Menu terbaik dalam anggaran, tapi AKG belum terpenuhi. {cara}."
        c3.metric("Gizi", f"Min. {short_pct(r['min_pct'])} AKG", help=bantuan)
    else:
        c3.metric("Gizi", "AKG terpenuhi", help=f"Semua zat gizi ≥ 100 % AKG. Biaya {cara}.")

    # metaheuristik gagal, jadi yang tampil hasil MILP
    if r["fallback_note"]:
        st.info(r["fallback_note"])

    # zat gizi yang masih kurang
    if r["short"]:
        pct = gizi.loc[M.MIN_NUTS, "pct_AKG"].sort_values()
        kurang = [f"{M.nut_name(c)} {short_pct(p)}" for c, p in pct.items() if p < 99.95]
        st.warning(
            f"Menu ini belum memenuhi AKG. Zat gizi yang masih kurang: {', '.join(kurang)}. "
            f"Untuk memenuhi AKG dibutuhkan minimal {M.rp(r['min_cost'])} per hari."
        )

# isi menu per waktu makan
def show_meals(menu):
    st.subheader("Menu per waktu makan")
    for waktu, part in menu.groupby("waktu_makan", sort=False):
        st.markdown(SLOT_LABEL[waktu])
        tabel = pd.DataFrame({
            "Bagian": part["posisi"].map(M.PART_LABEL),
            "Bahan": part["nama_bahan"],
            "Dimakan (g)": part["gram_dimakan"].map("{:.0f}".format),
            "Beli (g)": part["gram_beli"].map("{:.0f}".format),
            "≈ butir": [M.egg_pieces(k, g) for k, g in zip(part["kode"], part["gram_dimakan"])],
            "Biaya": part["rupiah"].map(M.rp),
        })
        st.dataframe(tabel, hide_index=True)

    # bahan yang punya data gizi kosong
    kosong = FOODS.loc[menu["kode"].unique(), M.MODEL_NUTS].isna().sum(axis=1)
    kosong = kosong[kosong > 0].sort_values(ascending=False)
    if len(kosong):
        daftar = [f"{FOODS.at[k, 'nama_bahan']} ({n} zat gizi)" for k, n in kosong.items()]
        st.caption(
            "Bahan dengan data gizi kosong pada TKPI (dihitung 0, lihat bagian keterbatasan): " + "; ".join(daftar)
        )
    st.caption(
        f"Menu ditambah minyak goreng {M.OIL['gram_per_hari']:.0f} g per hari (5 g per makan utama). Kolom "
        "Dimakan adalah berat bagian yang bisa dimakan, sedangkan kolom Beli adalah berat kotor (berat dimakan "
        "dibagi BDD TKPI)."
    )

# grafik % AKG
def show_nutrients(gizi):
    st.subheader("Pemenuhan gizi")
    data = gizi.dropna(subset=["AKG"]).reset_index(names="zat_gizi")
    data["label"] = data["zat_gizi"].map(M.NUT_LABEL)
    data["status"] = np.where(data["pct_AKG"] < 99.95, "kurang", "cukup")
    data.loc[~data["zat_gizi"].isin(M.MIN_NUTS), "status"] = "tanpa minimum"

    # batang dipotong di 400 % supaya grafik tetap kebaca
    data["pct"] = data["pct_AKG"].clip(upper=400)
    batang = alt.Chart(data).mark_bar().encode(
        x=alt.X("pct:Q", title="% AKG (dipotong di 400 %)", scale=alt.Scale(domain=[0, 400])),
        y=alt.Y("label:N", title=None, sort=None),
        color=alt.Color(
            "status:N",
            title=None,
            scale=alt.Scale(domain=["cukup", "kurang", "tanpa minimum"]),
            legend=alt.Legend(orient="top", columns=2),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Zat gizi"),
            alt.Tooltip("total:Q", title="Asupan", format=".1f"),
            alt.Tooltip("AKG:Q", format=".1f"),
            alt.Tooltip("pct_AKG:Q", title="% AKG", format=".0f"),
            alt.Tooltip("batas_atas:Q", title="Batas atas", format=".1f"),
        ],
    )
    garis = alt.Chart(pd.DataFrame({"x": [100]})).mark_rule(color="gray", strokeDash=[4, 3]).encode(x="x:Q")
    st.altair_chart(batang + garis, width="stretch")
    st.caption(
        "Garis putus-putus menandai 100 % AKG. Natrium hanya diberi batas atas karena garam dan bumbu tidak dihitung."
    )

# tabel batas atas
def show_limits(gizi):
    st.subheader("Batas atas asupan")
    batas = gizi.loc[["energi_kkal", *M.UL_NUTS]]
    tabel = pd.DataFrame({
        "Zat gizi": batas.index.map(M.NUT_LABEL),
        "Asupan": batas["total"].map(num),
        "Batas atas": batas["batas_atas"].map(num),
        "% batas": (100 * batas["total"] / batas["batas_atas"]).map("{:.0f} %".format),
    })
    st.dataframe(tabel, hide_index=True)
    st.caption(
        f"Batas atas mengikuti UL IOM/NASEM, CDRR untuk natrium, dan energi paling banyak {M.ENERGY_MAX_PCT:g} % AKG. "
        "UL vitamin A hanya berlaku untuk retinol (vitamin A dari bahan hewani), jadi vitamin A total dari karoten "
        "sayur dan buah boleh jauh di atas AKG."
    )

# daftar belanja, diurutkan dari yang termahal
def show_shopping(menu, nomor):
    st.subheader("Daftar belanja")
    belanja = menu.groupby("nama_bahan", as_index=False)[["gram_beli", "rupiah"]].sum()
    belanja = belanja.sort_values("rupiah", ascending=False)
    tabel = pd.DataFrame({
        "Bahan": belanja["nama_bahan"],
        "Beli (g)": belanja["gram_beli"].map("{:.0f}".format),
        "Biaya": belanja["rupiah"].map(M.rp),
    })
    st.dataframe(tabel, hide_index=True)
    st.download_button(
        "Unduh menu (CSV)",
        menu.to_csv(index=False).encode("utf-8"),
        file_name=f"stuncare_menu_menu{nomor}.csv",
        mime="text/csv",
    )

# ==== Hitung menu ====

# hasil terakhir disimpan di session_state supaya gak hilang waktu halaman berubah
if go:
    with st.spinner("Menghitung menu…"):
        hasil = make_menus(
            age=age,
            n=n_menus,
            differ=differ,
            algo=algo,
            avoid=avoid,
            must=must,
            once=once,
            budget=budget,
            seed=seed,
        )
    st.session_state["hasil"] = (*hasil, budget, n_menus)
if "hasil" not in st.session_state:
    st.stop()
menus, message, min_cost, budget, n_menus = st.session_state["hasil"]

# ==== Hasil ====

if min_cost and min_cost > budget:
    pesan = f"Anggaran {M.rp(budget)} di bawah biaya minimum untuk memenuhi 100 % AKG ({M.rp(min_cost)}). "
    if menus:
        pesan += "Menu di bawah ini adalah menu terbaik dalam anggaran, tapi belum memenuhi AKG. "
    st.warning(pesan + f"Perlu tambahan {M.rp(min_cost - budget)} supaya AKG terpenuhi.")
elif min_cost:
    st.success(
        f"Anggaran {M.rp(budget)} mencukupi. Biaya menu termurah yang memenuhi AKG adalah {M.rp(min_cost)}, sedangkan "
        "menu lainnya adalah variasi yang masih dalam anggaran."
    )
if not menus:
    st.error(message)
    st.stop()

ringkasan = (
    f"Dengan anggaran {M.rp(budget)} tersedia {len(menus)} menu dengan {M.count_foods(menus, M.DIFFER_DEFAULT)} jenis "
    f"lauk, sayur, dan buah yang berbeda ({M.count_foods(menus, ['lauk_hewani'])} lauk hewani)."
)
if len(menus) == n_menus:
    ringkasan += " Jumlah ini dibatasi oleh pengaturan jumlah menu maksimal, variasi lain masih tersedia."
st.info(ringkasan)
if message:
    st.caption(message)

# urutkan dari gizi terbaik lalu termurah
menus = sorted(menus, key=lambda r: (-round(r["min_pct"], 1) if r["short"] else 0, r["cost"]))
biaya = [M.rp(r["cost"] + M.OIL_COST) for r in menus]

st.subheader("Pilihan menu")
tabel = pd.DataFrame({
    "Menu": [f"Menu {i + 1}" for i in range(len(menus))],
    "Biaya per hari": biaya,
})
if any(r["short"] for r in menus):
    tabel["Pemenuhan gizi terendah"] = [f"{short_pct(r['min_pct'])} AKG" for r in menus]
st.dataframe(tabel, hide_index=True)

pick = st.selectbox("Lihat detail", range(len(menus)), format_func=lambda i: f"Menu {i + 1} · {biaya[i]}")
r = menus[pick]
menu = M.menu_table(r["prob"], r["F"], r["G"])
gizi = M.nutrient_table(r["prob"], r["F"], r["G"])

show_summary(r, gizi, budget)
left, right = st.columns([3, 2])
with left:
    show_meals(menu)
with right:
    show_nutrients(gizi)
    show_limits(gizi)
    show_shopping(menu, pick + 1)
