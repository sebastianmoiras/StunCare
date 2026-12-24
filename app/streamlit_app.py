"""Aplikasi StunCare: menu bahan makanan harian untuk balita 12-59 bulan.

Jalankan dari root repo: streamlit run app/streamlit_app.py
"""


from __future__ import annotations

import sys
from pathlib import Path

# supaya "import model" bisa dipakai dari root repo
sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model as M

st.set_page_config(page_title="StunCare", layout="wide")

# warna grafik
BAR = "#2a78d6"
BAR_LOW = "#d64545"
REF_INK = "#52514e"
GREY = "#9a9893"
# pilihan metode dan nama yang ditampilkan
ALGOS = {"MILP (optimal terbukti, disarankan)": "milp", "GA (terbaik di antara metaheuristik)": "ga",
         "BPSO": "bpso", "PSO": "pso"}
SLOT_LABEL = {"pagi": "Makan pagi", "selingan pagi": "Selingan pagi", "siang": "Makan siang",
              "selingan sore": "Selingan sore", "malam": "Makan malam"}
NUT_LABEL = {"energi_kkal": "Energi (kkal)", "protein_g": "Protein (g)", "lemak_g": "Lemak (g)",
             "karbohidrat_g": "Karbohidrat (g)", "serat_g": "Serat (g)", "kalsium_mg": "Kalsium (mg)",
             "fosfor_mg": "Fosfor (mg)", "besi_mg": "Besi (mg)", "natrium_mg": "Natrium (mg)",
             "kalium_mg": "Kalium (mg)", "tembaga_mg": "Tembaga (mg)", "seng_mg": "Seng (mg)",
             "vitamin_a_re": "Vitamin A (mcg RE)", "thiamin_mg": "Thiamin (mg)", "riboflavin_mg": "Riboflavin (mg)",
             "niasin_mg": "Niasin (mg)", "vitamin_c_mg": "Vitamin C (mg)", "retinol_mcg": "Vitamin A, retinol (mcg)"}


# format angka Indonesia, contoh 1.544,4
def num(x):
    return f"{x:,.1f}".replace(",", "#").replace(".", ",").replace("#", ".")


def rp(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def food_label(kode):
    row = M.FOODS.set_index("kode").loc[kode]
    return f"{row['nama_bahan']} ({M.PART_LABEL[row['posisi']].lower()})"


# hasil disimpan di cache supaya input yang sama tidak dihitung ulang
@st.cache_data(show_spinner=False)
def run_alternatives(age, n, differ, algo, avoid, must, seed, once, budget):
    return M.alternatives(age, n, differ, algo, set(avoid), list(must), seed, once, budget)


# ==== Input di sidebar ====
with st.sidebar:
    months = st.slider("Umur anak (bulan)", 12, 59, 24)
    age = M.age_group(months)
    st.caption(f"Kelompok AKG: {age} tahun (Permenkes 28/2019)")
    budget = st.number_input("Anggaran per hari (Rp, bahan + minyak goreng)", min_value=1_000, max_value=200_000,
                             value=None, step=1_000, placeholder="contoh: 20000")
    n_menus = st.number_input("Jumlah menu maksimal", 1, 50, M.MAX_MENUS, step=1,
                              help="Menu ditambah selama masih ada bahan baru yang muat dalam anggaran, "
                                   "sampai batas ini. Satu menu butuh sekitar 6 detik.")
    st.caption(f"Perkiraan waktu hitung: sekitar {max(1, round(n_menus * 6 / 60))} menit.")
    go = st.button("Buat menu", type="primary", use_container_width=True,
                   disabled=budget is None)
    if budget is None:
        st.caption("Isi anggaran dulu untuk membuat menu.")
    else:
        st.caption("Jika anggaran cukup, menu pertama adalah menu termurah yang memenuhi AKG dan menu berikutnya "
                   "menjadi variasi. Jika anggaran kurang, ditampilkan menu dengan pemenuhan gizi terbaik.")

    parts = list(M.PART_LABEL)
    with st.expander("Preferensi bahan"):
        codes = M.FOODS.sort_values(["posisi", "nama_bahan"])["kode"].tolist()
        must = st.multiselect("Wajib ada", codes, format_func=food_label, placeholder="Pilih bahan…")
        avoid = st.multiselect("Hindari (alergi / tidak suka / tidak tersedia)", [c for c in codes if c not in must],
                               format_func=food_label, placeholder="Pilih bahan…")

    with st.expander("Aturan variasi"):
        differ = st.multiselect("Antar menu alternatif, bagian ini sebisa mungkin berbeda", parts,
                                list(M.DIFFER_DEFAULT), format_func=M.PART_LABEL.get, placeholder="Pilih bagian…",
                                help="Menu berikutnya memakai sesedikit mungkin bahan bagian ini yang sudah "
                                     "muncul, lalu yang termurah, dan tetap dalam anggaran. Makanan pokok boleh "
                                     "sama.")
        fixed = ", ".join(M.PART_LABEL.get(p, p) for p in M.NO_REPEAT_POSITIONS)
        once = st.multiselect("Dalam 1 hari, bahan bagian ini juga tidak boleh diulang",
                              [p for p in parts if p not in M.NO_REPEAT_POSITIONS], [],
                              format_func=M.PART_LABEL.get, placeholder="Pilih bagian…",
                              help=(f"Sudah selalu berlaku (model skripsi): {fixed} tidak diulang dalam 1 hari. "
                                    "Di sini bisa ditambah, misalnya makanan pokok. Biaya bisa naik."
                                    if fixed else "Biaya bisa naik."))

    with st.expander("Pengaturan lanjutan (untuk penguji)"):
        algo_label = st.selectbox("Metode", list(ALGOS))
        algo = ALGOS[algo_label]
        seed = 0
        if algo != "milp":
            st.caption(f"{M.MAX_EVALS:,} evaluasi, parameter hasil tuning skripsi (#5.5). "
                       "Wajib-ada hanya dijamin oleh MILP. Kalau anggaran kurang, metode ini mencari menu dalam "
                       "anggaran dengan kekurangan gizi sekecil mungkin. Kalau metaheuristik tidak menemukan menu, "
                       "aplikasi menampilkan hasil MILP dengan keterangan.".replace(",", "."))
            seed = st.number_input("Seed angka acak", 0, 10_000, 0,
                                   help="Bawaan 0, ditetapkan sebelum melihat hasil. Mengganti seed hanya "
                                        "menunjukkan variasi antar-run, bukan cara mencari menu yang lebih baik.")

# ==== Judul dan penjelasan ====
st.title("StunCare")
st.markdown("Aplikasi ini menyusun rekomendasi bahan makanan harian untuk balita usia 12–59 bulan dengan biaya "
            "bahan serendah mungkin. Menu disusun agar memenuhi AKG Permenkes 28/2019, tidak melampaui batas atas "
            "asupan (UL), dan mengikuti pola tiga kali makan utama serta dua kali selingan buah.")
st.info("Aplikasi ini merupakan alat bantu pencegahan stunting, bukan alat diagnosis atau terapi. Menu dihitung dari "
        "data TKPI 2020 dan harga marketplace (November–Desember 2026), dan belum divalidasi oleh ahli gizi.")
evals = f"{M.MAX_EVALS:,}".replace(",", ".")
with st.expander("Tentang model, sumber data, dan keterbatasan"):
    st.markdown(f"""
Model

Model yang dipakai sama dengan model di skripsi, yaitu mencari menu 1 hari dengan biaya bahan paling murah dengan batasan
berikut:
- 16 zat gizi minimal 100 % AKG Permenkes 28/2019 sesuai kelompok umur. Natrium tidak diberi batas minimum karena garam dan
  bumbu tidak dihitung.
- 7 zat gizi tidak melewati batas atas (UL), natrium tidak melewati CDRR, dan energi paling banyak {M.ENERGY_MAX_PCT:g} % AKG.
- Menu terdiri dari 3 makan utama (pokok, 2 lauk hewani yang berbeda jenis, lauk nabati, dan sayur) dan 2 selingan buah.
- Porsi minimum 50 g pokok, 30 g lauk hewani, 25 g lauk nabati, 30 g sayur, dan 50 g buah, dengan kelipatan 5 g.
- Total lauk hewani minimal sama dengan lauk nabati. Lauk, sayur, dan buah tidak diulang dalam 1 hari.
- Minyak goreng 5 g per makan utama (15 g per hari). Gizi dan biayanya ikut dihitung.

Data

Data berisi {len(M.FOODS)} bahan mentah dari TKPI 2020. Harga adalah median harga listing Tokopedia pada November-Desember 2026,
lalu dihitung ulang per gram bagian yang dapat dimakan memakai BDD dari TKPI.

Metode

MILP menghasilkan menu yang terbukti paling murah. GA, BPSO, dan PSO adalah pembanding yang dijalankan sebanyak {evals}
evaluasi. Pada eksperimen skripsi, median biaya GA sekitar 8-10 %, BPSO sekitar 12 %, dan PSO sekitar 65-147 % lebih mahal dari
MILP. PSO juga tidak selalu menemukan menu yang memenuhi semua batasan.

Anggaran

Anggaran, bahan wajib, bahan yang dihindari, dan menu alternatif hanya ada di aplikasi, tidak dipakai di eksperimen.
- Jika anggaran cukup, menu pertama adalah menu termurah dan menu berikutnya adalah variasi yang masih dalam anggaran.
- Jika anggaran kurang, aplikasi mencari menu dengan pemenuhan gizi terbaik dalam anggaran. Batas atas dan pola menu tetap
  berlaku.

Keterbatasan

- Aplikasi ini masih proof of concept, belum divalidasi ahli gizi dan belum diuji pada anak.
- Nilai gizi yang kosong di TKPI dihitung 0, sehingga asupan sebenarnya bisa lebih tinggi dari hasil perhitungan, termasuk untuk
  zat gizi yang punya batas atas. Contohnya kerang segar yang kosong di 7 zat gizi, termasuk tembaga dan seng.
- BDD telur puyuh dan kerang di TKPI tercatat 100 % walaupun dijual dengan cangkang, sehingga biayanya bisa lebih murah dari
  kenyataan.
- Harga hanya dari satu periode dan bisa berbeda di tiap daerah.
- AKG yang dipakai adalah AKG per kelompok umur, bukan kebutuhan tiap anak. Kebutuhan tumbuh kejar anak stunting tidak dihitung.
- Perubahan gizi karena pemasakan serta garam dan bumbu tidak dihitung.
- Menu bisa berisi bahan yang jarang dimakan balita, misalnya beras menir. Bahan tersebut bisa dikeluarkan lewat pilihan Hindari.
- Folat, vitamin B12, vitamin D, dan iodium tidak dihitung karena tidak ada di TKPI.
- Jumlah butir telur adalah perkiraan dari berat telur tanpa cangkang.
""")

if must and algo != "milp":
    st.warning("Bahan wajib hanya dijamin masuk ke menu oleh MILP. Pada metaheuristik, bahan tersebut hanya tidak "
               "dikeluarkan dari pilihan.")

# ==== Hitung menu ====
# hasil terakhir disimpan di session_state supaya tidak hilang saat halaman berubah
if not go and "result" not in st.session_state:
    st.stop()
if go:
    with st.spinner("Menghitung menu…"):
        res = run_alternatives(age, int(n_menus), tuple(differ), algo, tuple(sorted(avoid)), tuple(sorted(must)),
                               int(seed), tuple(once), int(budget))
    st.session_state["result"] = (age, algo, res, budget, int(n_menus))
age, algo, res, budget, n_menus = st.session_state["result"]


# ==== Tampilkan satu menu ====
def show_menu(r, key):
    prob = r["prob"]
    menu = prob.menu(r["F"], r["G"])
    total = r["cost"] + M.OIL["rupiah_per_hari"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Biaya per hari", rp(total), help=f"bahan {rp(r['cost'])} + minyak goreng {M.OIL['gram_per_hari']:.0f} g "
                                              f"{rp(M.OIL['rupiah_per_hari'])}")
    c2.metric("Sisa anggaran", rp(budget - total))
    how = ("optimal terbukti (MILP)" if r["optimal"] else "metaheuristik, belum tentu optimal")
    if r["short"]:
        c3.metric("Gizi", f"Min. {r['min_pct']:.0f} % AKG", help="Menu terbaik dalam anggaran; AKG belum terpenuhi. "
                  + how + ".")
    else:
        c3.metric("Gizi", "AKG terpenuhi", help="Semua zat gizi ≥ 100 % AKG. Biaya " + how + ".")
    # metaheuristik gagal, yang tampil hasil MILP
    if r.get("fallback"):
        st.info(r["fallback_note"])
    if r["short"]:
        nut = prob.nutrients(r["F"], r["G"])
        # zat gizi yang masih kurang
        low = nut[(nut["pct_AKG"] < 99.95) & ~nut["zat_gizi"].isin(M.CFG["NOT_MIN_CONSTRAINT"])]
        st.warning("Menu ini belum memenuhi AKG. Zat gizi yang masih kurang: "
                   + ", ".join(f"{NUT_LABEL[z].split(' (')[0]} {p:.0f} %" for z, p in
                               zip(low.sort_values("pct_AKG")["zat_gizi"], low.sort_values("pct_AKG")["pct_AKG"]))
                   + f". Untuk memenuhi AKG dibutuhkan minimal {rp(r['min_cost'])} per hari.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Menu per waktu makan")
        for slot, part in menu.groupby("waktu_makan", sort=False):
            st.markdown(SLOT_LABEL[slot])
            t = pd.DataFrame({
                "Bagian": part["posisi"].map(M.PART_LABEL),
                "Bahan": part["nama_bahan"],
                "Dimakan (g)": part["gram_dimakan"].map("{:.0f}".format),
                "Beli (g)": part["gram_beli"].map("{:.0f}".format),
                "≈ butir": [("" if (p := M.pieces(k, g)) is None else f"{p:g}".replace(".", ",")) for k, g in
                            zip(part["kode"], part["gram_dimakan"])],
                "Biaya": part["rupiah"].map(rp),
            })
            st.dataframe(t, hide_index=True, use_container_width=True)
        # bahan yang punya data gizi kosong
        blank = M.FOODS.set_index("kode").loc[menu["kode"].unique(), M.MODEL_NUTS].isna().sum(axis=1)
        blank = blank[blank > 0]
        if len(blank):
            names = M.FOODS.set_index("kode")["nama_bahan"]
            st.caption("Bahan dengan data gizi kosong pada TKPI (dihitung 0, lihat bagian keterbatasan): "
                       + "; ".join(f"{names[k]} ({n} zat gizi)" for k, n in blank.sort_values(ascending=False).items()))
        st.caption(f"Menu ditambah minyak goreng {M.OIL['gram_per_hari']:.0f} g per hari (5 g per makan utama). "
                   "Kolom Dimakan adalah berat bagian yang dapat dimakan, sedangkan kolom Beli adalah berat kotor "
                   "(berat dimakan dibagi BDD TKPI).")
    with right:
        st.subheader("Pemenuhan gizi")
        nut = prob.nutrients(r["F"], r["G"])
        nut["label"] = nut["zat_gizi"].map(NUT_LABEL)
        # batang dipotong di 400 % supaya grafik tetap terbaca
        nut["pct"] = nut["pct_AKG"].clip(upper=400)
        nut["warna"] = np.where(nut["zat_gizi"].isin(M.CFG["NOT_MIN_CONSTRAINT"]), "tanpa minimum",
                                np.where(nut["pct_AKG"] < 99.95, "kurang", "cukup"))
        bars = alt.Chart(nut).mark_bar().encode(
            x=alt.X("pct:Q", title="% AKG (dipotong di 400 %)", scale=alt.Scale(domain=[0, 400])),
            y=alt.Y("label:N", sort=None, title=None),
            color=alt.Color("warna:N", scale=alt.Scale(domain=["cukup", "kurang", "tanpa minimum"],
                                                          range=[BAR, BAR_LOW, GREY]), legend=None),
            tooltip=[alt.Tooltip("label:N", title="Zat gizi"), alt.Tooltip("total:Q", title="Asupan", format=".1f"),
                     alt.Tooltip("AKG:Q", format=".1f"), alt.Tooltip("pct_AKG:Q", title="% AKG", format=".0f"),
                     alt.Tooltip("UL:Q", title="Batas atas (UL)", format=".1f"),
                     alt.Tooltip("maks:Q", title=f"Batas energi ({M.ENERGY_MAX_PCT or 0:g} % AKG)", format=".0f")])
        rule = alt.Chart(pd.DataFrame({"x": [100]})).mark_rule(color=REF_INK, strokeDash=[4, 3]).encode(x="x:Q")
        st.altair_chart(bars + rule, use_container_width=True)
        st.caption("Garis putus-putus menandai 100 % AKG. Natrium hanya diberi batas atas karena garam dan bumbu "
                   "tidak dihitung.")
        st.subheader("Batas atas asupan")
        lim = prob.upper_limits(r["F"], r["G"])
        st.dataframe(pd.DataFrame({
            "Zat gizi": lim["zat_gizi"].map(NUT_LABEL),
            "Asupan": lim["total"].map(num),
            "Batas atas": lim["batas"].map(num),
            "% batas": lim["pct_batas"].map("{:.0f} %".format),
        }), hide_index=True, use_container_width=True)
        st.caption(f"Batas atas mengikuti UL IOM/NASEM, CDRR untuk natrium, dan energi paling banyak "
                   f"{M.ENERGY_MAX_PCT or 0:g} % AKG. UL vitamin A hanya berlaku untuk retinol (vitamin A dari bahan "
                   "hewani), sehingga vitamin A total dari karoten sayur dan buah boleh jauh di atas AKG.")
        st.subheader("Daftar belanja")
        shop = M.shopping_list(menu)
        st.dataframe(pd.DataFrame({"Bahan": shop["nama_bahan"], "Beli (g)": shop["gram_beli"].map("{:.0f}".format),
                                   "Biaya": shop["rupiah"].map(rp)}), hide_index=True, use_container_width=True)
        st.download_button("Unduh menu (CSV)", menu.to_csv(index=False).encode("utf-8"),
                           file_name=f"stuncare_menu_{key}.csv", mime="text/csv", key=f"dl_{key}")


# ==== Hasil ====
ok = [r for r in res if r["ok"]]
failed = [r for r in res if not r["ok"]]
min_cost = next((r["min_cost"] for r in res if "min_cost" in r), None)
if min_cost is not None:
    if min_cost > budget:
        st.warning(f"Anggaran {rp(budget)} di bawah biaya minimum untuk memenuhi 100 % AKG ({rp(min_cost)}). "
                   f"Menu di bawah ini merupakan menu terbaik dalam anggaran, tetapi belum memenuhi AKG. "
                   f"Diperlukan tambahan {rp(min_cost - budget)} agar AKG terpenuhi.")
    else:
        st.success(f"Anggaran {rp(budget)} mencukupi. Biaya menu termurah yang memenuhi AKG adalah {rp(min_cost)}, "
                   "sedangkan menu lainnya merupakan variasi yang masih berada dalam anggaran.")
if ok:
    v = M.variety(ok)
    capped = len(ok) == n_menus and not failed
    st.info(f"Dengan anggaran {rp(budget)} tersedia {len(ok)} menu dengan {v['bahan']} jenis lauk, sayur, dan buah "
            f"yang berbeda ({v['hewani']} lauk hewani)."
            + (" Jumlah ini dibatasi oleh pengaturan jumlah menu maksimal; variasi lain masih tersedia."
               if capped else ""))
for r in failed:
    if r.get("no_new"):
        st.caption(r["message"])
    elif ok and "anggaran" in r["message"]:
        st.info(r["message"])
    else:
        st.error(r["message"])
if not ok:
    st.stop()

# urutkan dari gizi terbaik lalu termurah
ok = sorted(ok, key=lambda r: (-round(r["min_pct"], 1) if r["short"] else 0, r["cost"]))
costs = [r["cost"] + M.OIL["rupiah_per_hari"] for r in ok]
st.subheader("Pilihan menu")
overview = pd.DataFrame({
    "Menu": [f"Menu {i + 1}" for i in range(len(ok))],
    "Biaya per hari": [rp(c) for c in costs],
})
if any(r["short"] for r in ok):
    overview["Pemenuhan gizi terendah"] = [f"{r['min_pct']:.0f} % AKG" for r in ok]
st.dataframe(overview, hide_index=True, use_container_width=True)
pick = st.selectbox("Lihat detail", range(len(ok)), format_func=lambda i: f"Menu {i + 1} · {rp(costs[i])}")
show_menu(ok[pick], f"menu{pick + 1}")
