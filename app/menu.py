# Halaman Buat menu, input di sidebar dan hasil di tengah

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model as M

FOODS = M.FOODS.set_index("kode")

ALGOS = {
    "MILP (optimal terbukti, disarankan)": "milp",
    "GA (terbaik di antara metaheuristik)": "ga",
    "BPSO": "bpso",
    "PSO": "pso",
}

# perkiraan waktu hitung satu menu (detik), rata-rata dari uji 4 menu di Rp 20.000 dan Rp 60.000
SECONDS_PER_MENU = {"milp": 4, "ga": 21, "bpso": 19, "pso": 11}

SLOT_LABEL = {
    "pagi": "Makan pagi",
    "selingan pagi": "Selingan pagi",
    "siang": "Makan siang",
    "selingan sore": "Selingan sore",
    "malam": "Makan malam",
}

SLOT_ICON = {
    "pagi": ":material/wb_twilight:",
    "selingan pagi": ":material/nutrition:",
    "siang": ":material/light_mode:",
    "selingan sore": ":material/nutrition:",
    "malam": ":material/bedtime:",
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

    # pilihan anggaran tetap disimpan waktu umur diganti, dinaikkan kalau di bawah batas umur itu
    min_budget = M.MIN_BUDGET[age]
    st.session_state["anggaran"] = max(min_budget, st.session_state.get("anggaran", 20_000))
    budget = st.select_slider(
        "Anggaran per hari (bahan + minyak goreng)",
        range(min_budget, M.MAX_BUDGET + 1, M.BUDGET_STEP),
        format_func=M.rp,
        key="anggaran",
    )
    n_menus = st.slider(
        "Jumlah menu maksimal",
        min_value=1,
        max_value=M.MAX_MENUS,
        value=M.MAX_MENUS,
        help="Menu ditambah selama masih ada bahan baru yang muat dalam anggaran, sampai batas ini. "
             "Makin banyak menu, makin lama hitungnya.",
    )
    # diisi di bawah, soalnya waktunya tergantung metode yang dipilih
    tempat_waktu = st.empty()

    go = st.button(
        "Buat menu",
        icon=":material/restaurant_menu:",
        type="primary",
        width="stretch",
    )
    st.caption(
        "Kalau anggaran cukup, menu pertama adalah menu termurah yang memenuhi AKG dan menu berikutnya menjadi "
        "variasi. Kalau anggaran kurang, yang ditampilkan adalah menu dengan pemenuhan gizi terbaik."
    )

    with st.expander("Preferensi bahan", icon=":material/tune:"):
        codes = list(M.FOODS.sort_values(["posisi", "nama_bahan"])["kode"])
        must = st.multiselect("Wajib ada", codes, format_func=food_label, placeholder="Pilih bahan…")
        avoid = st.multiselect(
            "Hindari (alergi / tidak suka / tidak tersedia)",
            [c for c in codes if c not in must],
            format_func=food_label,
            placeholder="Pilih bahan…",
        )

    with st.expander("Aturan variasi", icon=":material/shuffle:"):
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

    with st.expander("Pengaturan lanjutan (untuk penguji)", icon=":material/science:"):
        algo = ALGOS[st.selectbox("Metode", list(ALGOS))]
        evals = f"{M.MAX_EVALS:,}".replace(",", ".")
        seed = 0
        if algo != "milp":
            st.caption(
                f"{evals} evaluasi, parameter hasil tuning skripsi (#5.5). Aturan menunya sama dengan MILP. Kalau "
                "anggaran kurang, metode ini mencari menu dalam anggaran dengan kekurangan gizi sekecil mungkin. "
                "Kalau tidak menemukan menu, hasilnya ditampilkan sebagai gagal."
            )
            seed = st.number_input(
                "Seed angka acak",
                min_value=0,
                max_value=10_000,
                value=0,
                help="Bawaan 0, ditetapkan sebelum melihat hasil. Mengganti seed hanya menunjukkan variasi "
                     "antar-run, bukan cara mencari menu yang lebih baik.",
            )

    detik = n_menus * SECONDS_PER_MENU[algo]
    lama = f"{detik} detik" if detik < 60 else f"{num(detik / 60)} menit"
    tempat_waktu.caption(f"Perkiraan waktu hitung: sekitar {lama}.")

# ==== Judul dan penjelasan ====

st.title("Buat menu")
st.markdown(
    "Aplikasi ini menyusun rekomendasi bahan makanan harian untuk balita usia 12–59 bulan dengan biaya bahan serendah "
    "mungkin. Menu disusun supaya memenuhi AKG Permenkes 28/2019, tidak melewati batas atas asupan (UL), dan mengikuti "
    "pola tiga kali makan utama serta dua kali selingan buah."
)

st.caption(
    "Hasil di halaman ini adalah perkiraan, bukan saran medis. Tetap konsultasikan kebutuhan gizi anak ke dokter atau "
    "ahli gizi. Penjelasan lain ada di Tentang Kita pada halaman Beranda."
)

# ==== Tampilan satu menu ====

# biaya, sisa anggaran, dan status gizi
def show_summary(r, gizi, budget):
    total = r["cost"] + M.OIL_COST
    cara = "optimal terbukti (MILP)" if r["optimal"] else "metaheuristik, belum tentu optimal"
    minyak = f"minyak goreng {M.OIL['gram_per_hari']:.0f} g {M.rp(M.OIL_COST)}"

    c1, c2, c3 = st.columns(3)
    c1.metric("Biaya per hari", M.rp(total), border=True, help=f"bahan {M.rp(r['cost'])} + {minyak}")
    c2.metric("Sisa anggaran", M.rp(budget - total), border=True)
    if r["short"]:
        bantuan = f"Menu terbaik dalam anggaran, tapi AKG belum terpenuhi. {cara}."
        c3.metric("Gizi", f"Min. {short_pct(r['min_pct'])} AKG", border=True, help=bantuan)
    else:
        c3.metric("Gizi", "AKG terpenuhi", border=True, help=f"Semua zat gizi ≥ 100 % AKG. Biaya {cara}.")

    # metode yang menghasilkan menu ini, bukan yang sedang dipilih di sidebar
    st.caption(f"Menu ini dihitung dengan metode {st.session_state['metode'].upper()}.")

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
    for waktu, part in menu.groupby("waktu_makan", sort=False):
        tabel = pd.DataFrame({
            "Bagian": part["posisi"].map(M.PART_LABEL),
            "Bahan": part["nama_bahan"],
            "Dimakan (g)": part["gram_dimakan"].map("{:.0f}".format),
            "Beli (g)": part["gram_beli"].map("{:.0f}".format),
            "≈ butir": [M.egg_pieces(k, g) for k, g in zip(part["kode"], part["gram_dimakan"])],
            "Biaya": part["rupiah"].map(M.rp),
        })
        with st.container(border=True):
            st.markdown(f"{SLOT_ICON[waktu]} **{SLOT_LABEL[waktu]}** · {M.rp(part['rupiah'].sum())}")
            st.dataframe(tabel, hide_index=True, height="content")

    # bahan yang punya data gizi kosong
    kosong = FOODS.loc[menu["kode"].unique(), M.MODEL_NUTS].isna().sum(axis=1)
    kosong = kosong[kosong > 0].sort_values(ascending=False)
    if len(kosong):
        daftar = [f"{FOODS.at[k, 'nama_bahan']} ({n} zat gizi)" for k, n in kosong.items()]
        st.caption(
            "Bahan dengan data gizi kosong pada TKPI (dihitung 0, jadi asupan sebenarnya bisa lebih tinggi): "
            + "; ".join(daftar)
        )
    st.caption(
        f"Menu ditambah minyak goreng {M.OIL['gram_per_hari']:.0f} g per hari (5 g per makan utama). Kolom "
        "Dimakan adalah berat bagian yang bisa dimakan, sedangkan kolom Beli adalah berat kotor (berat dimakan "
        "dibagi BDD TKPI)."
    )

# grafik % AKG
def show_nutrients(gizi):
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
            scale=alt.Scale(domain=["cukup", "kurang", "tanpa minimum"], range=["#83C9FF", "#E0A030", "#8A94A0"]),
            legend=alt.Legend(orient="top"),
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
    batas = gizi.loc[["energi_kkal", *M.UL_NUTS]]
    tabel = pd.DataFrame({
        "Zat gizi": batas.index.map(M.NUT_LABEL),
        "Asupan": batas["total"].map(num),
        "Batas atas": batas["batas_atas"].map(num),
        "% batas": (100 * batas["total"] / batas["batas_atas"]).map("{:.0f} %".format),
    })
    st.dataframe(tabel, hide_index=True, height="content")
    st.caption(
        f"Batas atas mengikuti UL IOM/NASEM, CDRR untuk natrium, dan energi paling banyak {M.ENERGY_MAX_PCT:g} % AKG. "
        "UL vitamin A hanya berlaku untuk retinol (vitamin A dari bahan hewani), jadi vitamin A total dari karoten "
        "sayur dan buah boleh jauh di atas AKG."
    )

# daftar belanja, diurutkan dari yang termahal
def show_shopping(menu, nomor):
    belanja = menu.groupby("nama_bahan", as_index=False)[["gram_beli", "rupiah"]].sum()
    belanja = belanja.sort_values("rupiah", ascending=False)
    tabel = pd.DataFrame({
        "Bahan": belanja["nama_bahan"],
        "Beli (g)": belanja["gram_beli"].map("{:.0f}".format),
        "Biaya": belanja["rupiah"].map(M.rp),
    })
    st.dataframe(tabel, hide_index=True, height="content")
    st.download_button(
        "Unduh menu (CSV)",
        menu.to_csv(index=False).encode("utf-8"),
        file_name=f"stuncare_menu_menu{nomor}.csv",
        mime="text/csv",
        icon=":material/download:",
    )

# seluruh hasil, dari status anggaran sampai detail menu
def show_results():
    menus, message, min_cost, n_failed, budget, n_menus = st.session_state["hasil"]
    metode = st.session_state["metode"].upper()

    if min_cost and min_cost > budget:
        pesan = f"Anggaran {M.rp(budget)} di bawah biaya minimum untuk memenuhi 100 % AKG ({M.rp(min_cost)}). "
        if menus:
            pesan += "Menu di bawah ini adalah menu terbaik dalam anggaran, tapi belum memenuhi AKG. "
        st.warning(pesan + f"Perlu tambahan {M.rp(min_cost - budget)} supaya AKG terpenuhi.")
    elif min_cost and metode != "MILP":
        st.markdown(
            f"Anggaran {M.rp(budget)} mencukupi. Biaya minimum untuk memenuhi AKG adalah {M.rp(min_cost)} (dihitung MILP)."
        )
    elif min_cost:
        st.markdown(
            f"Anggaran {M.rp(budget)} mencukupi. Biaya menu termurah yang memenuhi AKG adalah {M.rp(min_cost)}, "
            "sedangkan menu lainnya adalah variasi yang masih dalam anggaran."
        )
    if not menus:
        if n_failed:
            message = f"{metode}: {n_failed} dari {n_menus} menu gagal ditemukan. {message}"
        st.error(message)
        return
    if n_failed:
        st.warning(f"{metode}: {n_failed} dari {n_menus} menu gagal ditemukan.")

    ringkasan = (
        f"Dengan anggaran {M.rp(budget)} tersedia {len(menus)} menu dengan {M.count_foods(menus, M.DIFFER_DEFAULT)} "
        "jenis lauk, sayur, dan buah yang berbeda."
    )
    if len(menus) == n_menus:
        ringkasan += " Jumlah ini dibatasi oleh pengaturan jumlah menu maksimal, variasi lain masih tersedia."
    st.markdown(ringkasan)

    # jumlah bahan unik per bagian dari semua menu, bahan yang muncul berkali-kali dihitung sekali
    for kolom, bagian in zip(st.columns(len(M.DIFFER_DEFAULT)), M.DIFFER_DEFAULT):
        kolom.metric(M.PART_LABEL[bagian], M.count_foods(menus, [bagian]), border=True)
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
    else:
        tabel.insert(1, "Jenis", ["Termurah"] + ["Variasi"] * (len(menus) - 1))
        tabel["Selisih dari termurah"] = [M.rp(r["cost"] - menus[0]["cost"]) for r in menus]

    # bahan baru dihitung dari urutan tabel, yaitu bahan yang belum ada di menu-menu di atasnya
    jumlah = [M.count_foods(menus[:i], M.DIFFER_DEFAULT) for i in range(len(menus) + 1)]
    tabel["Bahan baru"] = np.diff(jumlah)
    st.dataframe(tabel, hide_index=True)
    st.caption("Bahan baru adalah jumlah lauk, sayur, dan buah yang belum ada di menu-menu di atasnya.")

    pick = st.selectbox("Lihat detail", range(len(menus)), format_func=lambda i: f"Menu {i + 1} · {biaya[i]}")
    r = menus[pick]
    menu = M.menu_table(r["prob"], r["F"], r["G"])
    gizi = M.nutrient_table(r["prob"], r["F"], r["G"])

    show_summary(r, gizi, budget)
    tab_menu, tab_gizi, tab_batas, tab_belanja = st.tabs([
        ":material/restaurant: Menu per waktu makan",
        ":material/bar_chart: Pemenuhan gizi",
        ":material/speed: Batas atas asupan",
        ":material/shopping_cart: Daftar belanja",
    ])
    with tab_menu:
        show_meals(menu)
    with tab_gizi:
        show_nutrients(gizi)
    with tab_batas:
        show_limits(gizi)
    with tab_belanja:
        show_shopping(menu, pick + 1)

# ==== Isi halaman ====

# hasil terakhir disimpan di session_state supaya gak hilang waktu halaman berubah
# hasil lama dihapus dari layar selama menghitung, supaya gak dikira hasil yang baru
area = st.empty()
if go:
    with area, st.spinner("Menghitung menu…"):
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
    st.session_state["metode"] = algo
if "hasil" in st.session_state:
    with area.container():
        show_results()
