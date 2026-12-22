"""
StunCare -- menu bahan makanan balita 12-59 bulan, biaya minimum, memenuhi AKG (pencegahan stunting),
dengan anggaran harian (lihat solve_day di app/model.py).

Model = model skripsi (notebooks/stuncare_skripsi.ipynb), dibaca lewat app/model.py.
Jalankan dari root repo:   streamlit run app/streamlit_app.py
"""

# File layout: imports and labels -> sidebar (inputs) -> header + model explanation -> compute the menus
# (cached) -> show_menu() for one menu (menu table, nutrient chart, shopping list) -> 1-day overview or 7-day plan.
# The model itself is in app/model.py; this file is only the user interface.

from __future__ import annotations

import sys
from pathlib import Path

# make "import model" work when Streamlit is started from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model as M

st.set_page_config(page_title="StunCare", layout="wide")   # browser tab title, wide layout

# colours of the nutrient chart
BAR = "#2a78d6"
BAR_LOW = "#d64545"
REF_INK = "#52514e"
GREY = "#9a9893"
# label shown in the dropdown -> algorithm name in model.RUNNERS (or "milp")
ALGOS = {"MILP (optimal terbukti, disarankan)": "milp", "GA (terbaik di antara metaheuristik)": "ga",
         "BPSO": "bpso", "PSO": "pso"}
# display names of the meal times and nutrients
SLOT_LABEL = {"pagi": "Makan pagi", "selingan pagi": "Selingan pagi", "siang": "Makan siang",
              "selingan sore": "Selingan sore", "malam": "Makan malam"}
NUT_LABEL = {"energi_kkal": "Energi (kkal)", "protein_g": "Protein (g)", "lemak_g": "Lemak (g)",
             "karbohidrat_g": "Karbohidrat (g)", "serat_g": "Serat (g)", "kalsium_mg": "Kalsium (mg)",
             "fosfor_mg": "Fosfor (mg)", "besi_mg": "Besi (mg)", "natrium_mg": "Natrium (mg)",
             "kalium_mg": "Kalium (mg)", "tembaga_mg": "Tembaga (mg)", "seng_mg": "Seng (mg)",
             "vitamin_a_re": "Vitamin A (mcg RE)", "thiamin_mg": "Thiamin (mg)", "riboflavin_mg": "Riboflavin (mg)",
             "niasin_mg": "Niasin (mg)", "vitamin_c_mg": "Vitamin C (mg)", "retinol_mcg": "Vitamin A, retinol (mcg)"}


# 1544.43 -> "1.544,4" (Indonesian number format)
def num(x):
    return f"{x:,.1f}".replace(",", "#").replace(".", ",").replace("#", ".")


# 16606.2 -> "Rp 16.606" (Indonesian thousands dot)
def rp(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")


# "Telur ayam ras, segar (lauk hewani)" for the multiselect lists
def food_label(kode):
    row = M.FOODS.set_index("kode").loc[kode]
    return f"{row['nama_bahan']} ({M.PART_LABEL[row['posisi']].lower()})"


# cached: the same inputs give the result instantly (MILP / metaheuristic runs are not repeated)
@st.cache_data(show_spinner=False)
def run_alternatives(age, n, differ, algo, avoid, must, seed, once, budget):
    return M.alternatives(age, n, differ, algo, set(avoid), list(must), seed, once, budget)


@st.cache_data(show_spinner=False)
def run_week(age, differ, window, algo, avoid, must, seed, once, budget):
    return M.week_plan(age, 7, differ, window, algo, set(avoid), list(must), seed, once, budget)


# ------------------------------------------------------------------ inputs (left sidebar)
# order = what a parent fills in: age, budget, plan type, button. Food preferences, variety rules and the
# method (a research setting) are folded away below the button.
with st.sidebar:
    months = st.slider("Umur anak (bulan)", 12, 59, 24)   # age in months (12-59)
    age = M.age_group(months)   # 12-47 -> "1-3", 48-59 -> "4-6"
    st.caption(f"Kelompok AKG: {age} tahun (Permenkes 28/2019)")
    # budget per day incl. cooking oil; required (no budget -> the button stays off)
    budget = st.number_input("Anggaran per hari (Rp, bahan + minyak goreng)", min_value=1_000, max_value=200_000,
                             value=None, step=1_000, placeholder="contoh: 20000")
    # 1 day with alternatives, or a 7-day plan
    mode = st.radio("Jenis rencana", ["1 hari: menu alternatif sesuai anggaran", "7 hari"], index=0)
    n_menus = M.MAX_MENUS
    if mode.startswith("1"):
        # upper limit only: menus stop earlier when the budget cannot buy a menu with a new food
        n_menus = st.number_input("Jumlah menu maksimal", 1, 50, M.MAX_MENUS, step=1,
                                  help="Menu ditambah selama masih ada bahan baru yang muat dalam anggaran, "
                                       "sampai batas ini. Satu menu butuh sekitar 6 detik.")
        st.caption(f"Perkiraan waktu hitung: sekitar {max(1, round(n_menus * 6 / 60))} menit.")
    go = st.button("Buat menu", type="primary", use_container_width=True,
                   disabled=budget is None)   # True only in the run where it was clicked
    if budget is None:
        st.caption("Isi anggaran dulu untuk membuat menu.")
    else:
        st.caption("Jika anggaran cukup, menu pertama adalah menu termurah yang memenuhi AKG dan menu berikutnya "
                   "menjadi variasi. Jika anggaran kurang, ditampilkan menu dengan pemenuhan gizi terbaik.")

    parts = list(M.PART_LABEL)   # pokok, lauk_hewani, lauk_nabati, sayur, buah
    with st.expander("Preferensi bahan"):
        # all food codes, grouped by position then name
        codes = M.FOODS.sort_values(["posisi", "nama_bahan"])["kode"].tolist()
        must = st.multiselect("Wajib ada", codes, format_func=food_label, placeholder="Pilih bahan…")
        avoid = st.multiselect("Hindari (alergi / tidak suka / tidak tersedia)", [c for c in codes if c not in must],
                               format_func=food_label, placeholder="Pilih bahan…")

    with st.expander("Aturan variasi"):
        window = 1
        if mode.startswith("1"):
            differ = st.multiselect("Antar menu alternatif, bagian ini sebisa mungkin berbeda", parts,
                                    list(M.DIFFER_DEFAULT), format_func=M.PART_LABEL.get, placeholder="Pilih bagian…",
                                    help="Menu berikutnya memakai sesedikit mungkin bahan bagian ini yang sudah "
                                         "muncul, lalu yang termurah, dan tetap dalam anggaran. Makanan pokok boleh "
                                         "sama.")
        else:
            differ = st.multiselect("Antarhari, bagian ini sebisa mungkin tidak diulang", parts,
                                    list(M.DIFFER_DEFAULT), format_func=M.PART_LABEL.get, placeholder="Pilih bagian…")
            window = 6   # every earlier day of the week, so a bigger budget gives a more varied week
        # parts that never repeat within a day (experiment rule); the user may add more (e.g. pokok)
        fixed = ", ".join(M.PART_LABEL.get(p, p) for p in M.NO_REPEAT_POSITIONS)
        once = st.multiselect("Dalam 1 hari, bahan bagian ini juga tidak boleh diulang",
                              [p for p in parts if p not in M.NO_REPEAT_POSITIONS], [],
                              format_func=M.PART_LABEL.get, placeholder="Pilih bagian…",
                              help=(f"Sudah selalu berlaku (model skripsi): {fixed} tidak diulang dalam 1 hari. "
                                    "Di sini bisa ditambah, misalnya makanan pokok. Biaya bisa naik."
                                    if fixed else "Biaya bisa naik."))

    # the method is a research setting, not a parent's choice: MILP by default
    with st.expander("Pengaturan lanjutan (untuk penguji)"):
        algo_label = st.selectbox("Metode", list(ALGOS))
        algo = ALGOS[algo_label]   # internal name
        # metaheuristics are random: a fixed seed (0, set before seeing any result) gives the same menu for the
        # same input. Changing it only shows the run-to-run variation.
        seed = 0
        if algo != "milp":
            st.caption(f"{M.MAX_EVALS:,} evaluasi, parameter hasil tuning skripsi (#5.5). "
                       "Wajib-ada hanya dijamin oleh MILP. Kalau anggaran kurang, metode ini mencari menu dalam "
                       "anggaran dengan kekurangan gizi sekecil mungkin. Kalau metaheuristik tidak menemukan menu, "
                       "aplikasi menampilkan hasil MILP dengan keterangan.".replace(",", "."))
            seed = st.number_input("Seed angka acak", 0, 10_000, 0,
                                   help="Bawaan 0, ditetapkan sebelum melihat hasil. Mengganti seed hanya "
                                        "menunjukkan variasi antar-run, bukan cara mencari menu yang lebih baik.")

# ------------------------------------------------------------------ header
# fixed texts: what the app does, disclaimer, model explanation
st.title("StunCare")
st.markdown("Aplikasi ini menyusun rekomendasi bahan makanan harian untuk balita usia 12–59 bulan dengan biaya "
            "bahan serendah mungkin. Menu disusun agar memenuhi AKG Permenkes 28/2019, tidak melampaui batas atas "
            "asupan (UL), dan mengikuti pola tiga kali makan utama serta dua kali selingan buah.")
st.info("Aplikasi ini merupakan alat bantu pencegahan stunting, bukan alat diagnosis atau terapi. Menu dihitung dari "
        "data TKPI 2020 dan harga marketplace (November–Desember 2026), dan belum divalidasi oleh ahli gizi.")
# energy-cap line of the explanation (empty if the exported model has no cap)
energy_rule = (f"- Energi paling banyak {M.ENERGY_MAX_PCT:g} % AKG, sesuai batas kecukupan energi \"lebih\" pada "
               "Studi Diet Total SKMI 2014 (Siswanto dkk., 2014).\n" if M.ENERGY_MAX_PCT else "")
with st.expander("Tentang model, sumber data, dan keterbatasan"):
    st.markdown(f"""
**Model.** Model yang digunakan sama dengan model pada skripsi. Fungsi tujuannya adalah meminimalkan biaya bahan
per hari dengan batasan sebagai berikut.
- Asupan setiap zat gizi minimal 100 % AKG Permenkes 28/2019 untuk 16 zat gizi, sesuai kelompok umur (12–47 bulan
  menggunakan AKG 1–3 tahun, 48–59 bulan menggunakan AKG 4–6 tahun). Natrium tidak diberi batas bawah karena garam
  dan bumbu tidak dihitung.
- Asupan tidak melampaui UL DRI untuk 7 zat gizi dan CDRR natrium (NASEM, 2019).
{energy_rule}- Menu terdiri dari 3 kali makan utama dan 2 kali selingan buah. Setiap makan utama berisi makanan pokok,
  2 lauk hewani dari jenis yang berbeda (telur, ikan, unggas, atau daging), lauk nabati, dan sayur.
- Porsi minimum per bagian adalah 50 g makanan pokok, 30 g lauk hewani, 25 g lauk nabati, 30 g sayur, dan 50 g buah
  (Perdirjen Kesmas 1622/2023, Tabel 2.6). Berat dibulatkan ke kelipatan 5 g.
- Minyak goreng ditetapkan 5 g per makan utama (15 g per hari). Kandungan gizinya ikut dihitung dan biayanya
  ditambahkan ke biaya menu.

**Data.** Data terdiri dari {len(M.FOODS)} bahan mentah TKPI 2020 yang lolos tahap pra-pemrosesan. Harga merupakan
median harga listing Tokopedia (November–Desember 2026) per 100 g berat beli. Biaya per gram bagian yang dimakan
dihitung dengan membagi harga dengan BDD (berat dapat dimakan) pada TKPI.

**Algoritma.** MILP (HiGHS) menghasilkan solusi optimal yang terbukti sehingga digunakan sebagai acuan. GA, BPSO,
dan PSO dijalankan sebanyak {M.MAX_EVALS:,} evaluasi dengan parameter hasil *tuning*. Pada eksperimen skripsi
(30 *seed*, *run* 19 Desember 2026), median biaya GA berada sekitar 8–10 %, BPSO sekitar 12 %, dan PSO sekitar
65–147 % di atas optimum MILP. PSO juga tidak selalu menemukan menu yang memenuhi seluruh batasan.

**Anggaran.** Anggaran merupakan fitur aplikasi dan tidak digunakan pada eksperimen. Biaya minimum yang memenuhi AKG
dihitung terlebih dahulu dengan MILP.
- Jika anggaran sama dengan atau lebih besar dari biaya minimum, menu pertama adalah menu termurah. Menu berikutnya
  disusun agar sesedikit mungkin mengulang lauk, sayur, dan buah yang sudah muncul, kemudian dipilih yang termurah,
  dengan biaya tidak melebihi anggaran. Semakin besar anggaran, semakin banyak variasi menu yang dapat disusun.
- Jika anggaran lebih kecil dari biaya minimum, AKG 100 % tidak dapat dicapai. Aplikasi mencari menu dalam anggaran
  dengan persentase AKG terendah yang paling tinggi, kemudian total kekurangan gizi yang paling kecil. Batas atas
  (UL), batas energi, pola menu, dan aturan lauk hewani minimal sama dengan lauk nabati tetap berlaku. Pendekatan ini
  serupa dengan *goal programming* pada Optifood (WHO/LSHTM) dan berlaku untuk keempat metode. MILP menyelesaikannya
  secara eksak, sedangkan GA, BPSO, dan PSO menggunakan urutan tujuan yang sama sebagai fungsi *fitness*.
- Anggaran tidak dihabiskan sebagai tujuan karena asupan di atas AKG tidak menambah manfaat dan dapat menghasilkan
  porsi yang tidak wajar.

**Fitur tambahan di luar eksperimen.** Fitur bahan wajib dan bahan yang dihindari, menu alternatif, larangan
mengulang bahan dalam satu hari, serta rencana 7 hari menggunakan model 1 hari yang sama dengan batasan tambahan.
Rencana 7 hari disusun per hari. Setiap hari dibuat agar sesedikit mungkin mengulang bahan dari hari-hari
sebelumnya, kemudian dipilih yang termurah, sehingga rencana ini bukan satu solusi optimum untuk seluruh minggu.

**Pembanding biaya.** Angka berikut hanya sebagai konteks, bukan validasi.
- Garis kemiskinan makanan BPS Maret 2026 sebesar Rp499.886 per kapita per bulan (sekitar Rp16.663 per hari).
- Anggaran bahan MBG untuk balita sebesar Rp8.000 per porsi untuk satu kali makan (BGN, Februari 2026).

**Keterbatasan.** Aplikasi ini merupakan *proof of concept* yang belum divalidasi ahli gizi dan belum diuji pada anak.
- Nilai gizi yang kosong pada TKPI dihitung 0. Pada TKPI, sel kosong berarti tidak dianalisis, bukan 0, sehingga
  pemenuhan AKG bersifat konservatif, sedangkan zat gizi yang memiliki UL dapat lebih tinggi dari hasil perhitungan.
  Sebagai contoh, kerang segar tidak memiliki data untuk 7 zat gizi, termasuk tembaga dan seng.
- BDD diambil dari TKPI, bukan diukur dari produk yang dijual. Telur puyuh dan kerang tercatat dengan BDD 100 %
  walaupun dijual bercangkang, sehingga harga per gram bagian yang dimakan dapat lebih rendah dari kenyataan.
- Harga berasal dari satu periode, sedangkan harga pasar berbeda antardaerah. Sebagian bahan memiliki kurang dari
  5 listing.
- Target yang digunakan adalah AKG per kelompok umur, bukan kebutuhan individu. Menu ditujukan untuk pencegahan,
  sehingga kebutuhan tumbuh kejar pada anak stunting tidak dimodelkan.
- Nilai gizi yang digunakan adalah nilai bahan mentah. Perubahan gizi akibat pemasakan serta bumbu dan garam selain
  minyak tidak dihitung.
- Batasan kelaziman konsumsi terbatas karena tidak tersedia data konsumsi balita. Menu dapat memuat bahan yang jarang
  dikonsumsi balita, misalnya beras menir atau sukun tua sebagai buah. Bahan tersebut dapat dikeluarkan melalui
  pilihan Hindari.
- Zat gizi yang tidak tersedia pada TKPI, seperti folat, vitamin B12, vitamin D, dan iodium, tidak dapat dijadikan
  batasan.
- Perkiraan jumlah butir telur menggunakan berat tanpa cangkang per butir dari hasil penimbangan (telur puyuh 8,92 g,
  ayam ras 54,7 g, ayam kampung 35,3 g, dan bebek 60,7 g).
""".replace("200,000", "200.000"))

# MILP forces must-have foods into the menu (u_i >= 1); metaheuristics cannot
if must and algo != "milp":
    st.warning("Bahan wajib hanya dijamin masuk ke menu oleh MILP. Pada metaheuristik, bahan tersebut hanya tidak "
               "dikeluarkan dari pilihan.")

# ------------------------------------------------------------------ compute
# nothing to show until the button is pressed once; the last result is kept in session_state so the page
# can be redrawn (e.g. switching tabs) without recomputing
if not go and "result" not in st.session_state:
    st.info("Isi umur anak dan anggaran per hari pada panel kiri, lalu tekan Buat menu. "
            "Pada layar HP, panel dibuka melalui tanda » di kiri atas.")
    st.stop()
if go:
    with st.spinner("Menghitung menu…"):
        if mode.startswith("1"):
            res = run_alternatives(age, int(n_menus), tuple(differ), algo, tuple(sorted(avoid)), tuple(sorted(must)),
                                   int(seed), tuple(once), int(budget))
        else:
            res = run_week(age, tuple(differ), window, algo, tuple(sorted(avoid)), tuple(sorted(must)), int(seed),
                           tuple(once), int(budget))
    st.session_state["result"] = (mode, age, algo, res, budget)
mode, age, algo, res, budget = st.session_state["result"]   # the last computed result


# ------------------------------------------------------------------ one menu
# draws one menu: cost metrics, menu per meal, nutrient chart, shopping list, download
def show_menu(r, key):
    prob = r["prob"]
    menu = prob.menu(r["F"], r["G"])   # table: meal, position, food, grams, Rp
    total = r["cost"] + M.OIL["rupiah_per_hari"]   # foods + cooking oil
    c1, c2, c3 = st.columns(3)
    c1.metric("Biaya per hari", rp(total), help=f"bahan {rp(r['cost'])} + minyak goreng {M.OIL['gram_per_hari']:.0f} g "
                                              f"{rp(M.OIL['rupiah_per_hari'])}")
    c2.metric("Sisa anggaran", rp(budget - total))
    # short value so the metric is not cut off; the method detail goes into the help text
    how = ("optimal terbukti (MILP)" if r["optimal"] else "metaheuristik, belum tentu optimal")
    if r["short"]:
        c3.metric("Gizi", f"Min. {r['min_pct']:.0f} % AKG", help="Menu terbaik dalam anggaran; AKG belum terpenuhi. "
                  + how + ".")
    else:
        c3.metric("Gizi", "AKG terpenuhi", help="Semua zat gizi ≥ 100 % AKG. Biaya " + how + ".")
    if r.get("fallback"):                           # metaheuristic failed -> this menu is the MILP result
        st.info(r["fallback_note"])
    if r["short"]:                                  # zone 1: name the nutrients below 100 % AKG
        nut = prob.nutrients(r["F"], r["G"])
        low = nut[(nut["pct_AKG"] < 99.95) & ~nut["zat_gizi"].isin(M.CFG["NOT_MIN_CONSTRAINT"])]
        st.warning("Menu ini belum memenuhi AKG. Zat gizi yang masih kurang: "
                   + ", ".join(f"{NUT_LABEL[z].split(' (')[0]} {p:.0f} %" for z, p in
                               zip(low.sort_values("pct_AKG")["zat_gizi"], low.sort_values("pct_AKG")["pct_AKG"]))
                   + f". Untuk memenuhi AKG dibutuhkan minimal {rp(r['min_cost'])} per hari.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Menu per waktu makan")
        for slot, part in menu.groupby("waktu_makan", sort=False):
            st.markdown(f"**{SLOT_LABEL[slot]}**")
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
        nut = prob.nutrients(r["F"], r["G"])   # intake vs AKG/UL per nutrient
        nut["label"] = nut["zat_gizi"].map(NUT_LABEL)
        nut["pct"] = nut["pct_AKG"].clip(upper=400)   # cap bars at 400 % so the chart stays readable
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
        lim = prob.upper_limits(r["F"], r["G"])   # same limits as the model constraints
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
        shop = M.shopping_list(menu)   # one row per food for the whole day
        st.dataframe(pd.DataFrame({"Bahan": shop["nama_bahan"], "Beli (g)": shop["gram_beli"].map("{:.0f}".format),
                                   "Biaya": shop["rupiah"].map(rp)}), hide_index=True, use_container_width=True)
        st.download_button("Unduh menu (CSV)", menu.to_csv(index=False).encode("utf-8"),
                           file_name=f"stuncare_menu_{key}.csv", mime="text/csv", key=f"dl_{key}")


# ------------------------------------------------------------------ results
# alternatives/week_plan stop at the first menu that cannot be made; show its message, then the menus that worked
ok = [r for r in res if r["ok"]]
failed = [r for r in res if not r["ok"]]
min_cost = next((r["min_cost"] for r in res if "min_cost" in r), None)   # cheapest menu meeting AKG (incl. oil)
if min_cost is not None:                 # budget summary above the menus
    if min_cost > budget:
        st.warning(f"Anggaran {rp(budget)} di bawah biaya minimum untuk memenuhi 100 % AKG ({rp(min_cost)}). "
                   f"Menu di bawah ini merupakan menu terbaik dalam anggaran, tetapi belum memenuhi AKG. "
                   f"Diperlukan tambahan {rp(min_cost - budget)} agar AKG terpenuhi.")
    else:
        st.success(f"Anggaran {rp(budget)} mencukupi. Biaya menu termurah yang memenuhi AKG adalah {rp(min_cost)}, "
                   "sedangkan menu lainnya merupakan variasi yang masih berada dalam anggaran.")
if mode.startswith("1") and ok:                    # what the budget buys: variety over all menus
    v = M.variety(ok)
    capped = len(ok) == n_menus and not failed
    st.info(f"Dengan anggaran {rp(budget)} tersedia {len(ok)} menu dengan {v['bahan']} jenis lauk, sayur, dan buah "
            f"yang berbeda ({v['hewani']} lauk hewani)."
            + (" Jumlah ini dibatasi oleh pengaturan jumlah menu maksimal; variasi lain masih tersedia."
               if capped else ""))
for r in failed:
    if r.get("no_new"):                             # the budget cannot buy more variety
        st.caption(r["message"])
    elif ok and "anggaran" in r["message"]:   # fewer menus than asked: the budget is the limit
        st.info(r["message"])
    else:                                           # every failure that reaches here is proven by MILP
        st.error(r["message"])
if not ok:
    st.stop()

# 1 day: one tab per alternative menu; 7 days: overview table + one tab per day
if mode.startswith("1"):
    # budget enough: cheapest first. Budget short: best nutrition first (highest lowest-%AKG), then cheapest
    ok = sorted(ok, key=lambda r: (-round(r["min_pct"], 1) if r["short"] else 0, r["cost"]))
    costs = [r["cost"] + M.OIL["rupiah_per_hari"] for r in ok]   # Rp per day incl. oil
    st.subheader("Pilihan menu")
    overview = pd.DataFrame({
        "Menu": [f"Menu {i + 1}" for i in range(len(ok))],
        "Biaya per hari": [rp(c) for c in costs],
    })
    if any(r["short"] for r in ok):                 # budget short: the nutrition level is what differs
        overview["Pemenuhan gizi terendah"] = [f"{r['min_pct']:.0f} % AKG" for r in ok]
    st.dataframe(overview, hide_index=True, use_container_width=True)
    pick = st.selectbox("Lihat detail", range(len(ok)), format_func=lambda i: f"Menu {i + 1} · {rp(costs[i])}")
    show_menu(ok[pick], f"menu{pick + 1}")
else:
    costs = [r["cost"] + M.OIL["rupiah_per_hari"] for r in ok]   # Rp per day incl. oil
    st.subheader(f"Rencana {len(ok)} hari · total {rp(sum(costs))}")
    st.caption("Setiap hari disusun agar sesedikit mungkin mengulang lauk, sayur, dan buah dari hari-hari "
               "sebelumnya, kemudian dipilih yang termurah dalam anggaran. Rencana ini disusun per hari, bukan "
               "satu optimum untuk seluruh minggu.")
    overview = pd.DataFrame({"Hari": [f"Hari {d + 1}" for d in range(len(ok))], "Biaya": [rp(c) for c in costs]})
    st.dataframe(overview, hide_index=True, use_container_width=True)
    tabs = st.tabs([f"Hari {d + 1}" for d in range(len(ok))])
    for d, (tab, r) in enumerate(zip(tabs, ok)):
        with tab:
            show_menu(r, f"hari{d + 1}")
