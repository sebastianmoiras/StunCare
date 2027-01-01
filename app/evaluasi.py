# Halaman Model Evaluation, dashboard hasil eksperimen skripsi
# Semua angka dihitung dari log eksperimen yang tersimpan, eksperimennya tidak dijalankan ulang

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import mannwhitneyu

import model as M

LOG_DIR = M.APP_DATA.parent / "skripsi"
ALGOS = ["GA", "BPSO", "PSO"]
PAIRS = [("GA", "PSO"), ("BPSO", "PSO"), ("GA", "BPSO")]
ALPHA = 0.05

# waktu MILP tidak ada di log, jadi diambil dari tabel #6.1 di notebook (detik)
MILP_SECONDS = {"1-3": 1.61, "4-6": 1.17}

# warna tetap untuk tiap metode, sudah dicek aman untuk buta warna di latar gelap
COLOR = alt.Color(
    "metode:N",
    legend=None,
    scale=alt.Scale(domain=ALGOS, range=["#3987e5", "#d95926", "#199e70"]),
)

# hyperparameter tiap metode, (nama kolom, nama di layar, arti)
PARAMS = {
    "GA": [
        ("pop", "Populasi", "Jumlah menu di tiap generasi"),
        ("pc", "Peluang crossover", "Peluang dua menu digabung jadi menu baru"),
        ("pm_genes", "Gen yang dimutasi", "Rata-rata gen yang diubah acak tiap menu"),
        ("sigma", "Sigma mutasi", "Besar perubahan gen saat mutasi"),
        ("tournament_k", "Ukuran turnamen", "Jumlah menu yang diadu saat memilih parent"),
        ("elitism", "Elitism", "Menu terbaik yang langsung lolos"),
        ("crossover_kind", "Jenis crossover", "Cara dua menu digabung"),
    ],
    "BPSO": [
        ("pop", "Populasi", "Jumlah partikel"),
        ("c1", "c1", "Tarikan ke hasil terbaik partikel itu sendiri"),
        ("c2", "c2", "Tarikan ke hasil terbaik seluruh partikel"),
        ("vmax", "Vmax", "Batas kecepatan partikel"),
    ],
    "PSO": [
        ("pop", "Populasi", "Jumlah partikel"),
        ("w_max", "w awal", "Inertia di awal pencarian"),
        ("w_min", "w akhir", "Inertia di akhir pencarian"),
        ("c1", "c1", "Tarikan ke hasil terbaik partikel itu sendiri"),
        ("c2", "c2", "Tarikan ke hasil terbaik seluruh partikel"),
        ("vmax_frac", "Vmax", "Batas kecepatan partikel (0-1)"),
    ],
}

# format angka Indonesia, contoh 12,6
def num(x, digit=1):
    return f"{x:,.{digit}f}".replace(",", "#").replace(".", ",").replace("#", ".")

# p-value kecil ditulis < 0,001 supaya gampang dibaca
def p_text(p):
    return "< 0,001" if p < 0.001 else num(p, 3)

# ==== Data ====

# 30 run per metode per umur
@st.cache_data
def load_runs():
    runs = pd.read_csv(LOG_DIR / "compare_runs.csv")
    runs["metode"] = runs["algo"].str.upper()
    runs["biaya"] = runs["biaya_bahan"] + M.OIL_COST
    return runs

# rata-rata tiap konfigurasi tuning, sama seperti #5.5 di notebook
@st.cache_data
def load_tuning():
    tune = pd.read_csv(LOG_DIR / "tuning_runs.csv")
    tune["metode"] = tune["algo"].str.upper()
    hasil = tune.groupby(["metode", "config"], as_index=False).agg(
        peringkat=("peringkat", "median"),
        feasible=("feasible", lambda x: 100 * x.mean()),
        selisih=("selisih_MILP_pct", "median"),
        detik=("detik", "median"),
    )
    semua = sorted({kolom for daftar in PARAMS.values() for kolom, _, _ in daftar})
    return hasil.merge(tune.drop_duplicates("config")[["config", *semua]], on="config")

# Mann-Whitney U tiap pasangan pakai ranking Deb, lalu Holm correction, sama seperti #6.4 di notebook
@st.cache_data
def run_tests(age):
    d = load_runs().query("umur == @age")
    rows = []
    for a, b in PAIRS:
        x = d.loc[d["metode"] == a, "peringkat"]
        y = d.loc[d["metode"] == b, "peringkat"]
        U, p = mannwhitneyu(x, y, alternative="two-sided")
        # U kecil artinya peringkat a lebih bagus
        rows.append({"a": a, "b": b, "p": p, "menang": a if U < len(x) * len(y) / 2 else b})
    uji = pd.DataFrame(rows).sort_values("p", ignore_index=True)
    uji["p_holm"] = (uji["p"] * [3, 2, 1]).cummax().clip(upper=1)
    return uji

# ==== Judul dan filter ====

st.title("Evaluasi model")
st.markdown(
    "Halaman ini menunjukkan seberapa dekat hasil GA, BPSO, dan PSO ke menu termurah yang terbukti optimal dari MILP. "
    "Ukurannya adalah **selisih biaya dari MILP**, makin kecil makin bagus, dan 0 % berarti sama dengan optimal."
)

kiri, kanan = st.columns(2)
age = kiri.segmented_control(
    "Kelompok umur",
    list(M.CFG["MILP_COST"]),
    default="1-3",
    required=True,
    format_func=lambda a: f"{a} tahun",
)
pilih = kanan.pills("Metode", ALGOS, default=ALGOS, selection_mode="multi")
metode = [a for a in ALGOS if a in pilih]

runs = load_runs()
data = runs[(runs["umur"] == age) & runs["metode"].isin(metode)]
optimal = M.CFG["MILP_COST"][age] + M.OIL_COST

tab_ringkas, tab_sebaran, tab_uji, tab_param = st.tabs([
    ":material/dashboard: Ringkasan",
    ":material/scatter_plot: Sebaran hasil",
    ":material/science: Uji statistik",
    ":material/tune: Parameter",
])

# ==== Ringkasan ====

# batang mendatar dengan angka di ujungnya
def bar_chart(tabel, kolom, judul, satuan):
    tabel = tabel.assign(teks=[f"{num(x)} {satuan}" for x in tabel[kolom]])
    dasar = alt.Chart(tabel).encode(
        x=alt.X(f"{kolom}:Q", title=judul, scale=alt.Scale(domain=[0, tabel[kolom].max() * 1.2])),
        y=alt.Y("metode:N", title=None, sort=ALGOS),
        tooltip=[alt.Tooltip("metode:N", title="Metode"), alt.Tooltip("teks:N", title=judul)],
    )
    batang = dasar.mark_bar(size=22, cornerRadiusEnd=4).encode(color=COLOR)
    label = dasar.mark_text(align="left", dx=6, color="#d0d3d9").encode(text="teks:N")
    return (batang + label).properties(height=60 + 45 * len(tabel))

with tab_ringkas:
    ringkas = data.groupby("metode").agg(
        feasible=("feasible", "sum"),
        jumlah=("feasible", "size"),
        median=("selisih_MILP_pct", "median"),
        terbaik=("selisih_MILP_pct", "min"),
        terburuk=("selisih_MILP_pct", "max"),
        detik=("detik", "median"),
    ).reindex(metode).reset_index()

    kartu = st.columns(1 + len(metode))
    kartu[0].metric("MILP (optimal)", M.rp(optimal), border=True, help="Biaya per hari, sudah termasuk minyak goreng.")
    for kolom, r in zip(kartu[1:], ringkas.itertuples()):
        kolom.metric(
            r.metode,
            f"+{num(r.median)} %",
            border=True,
            help=f"Median selisih biaya dari MILP, dari {r.feasible} run yang memenuhi semua aturan.",
        )

    if metode:
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("**Selisih biaya dari MILP**")
            st.altair_chart(bar_chart(ringkas, "median", "Median selisih", "%"), width="stretch")
        with c2.container(border=True):
            st.markdown("**Waktu hitung**")
            st.altair_chart(bar_chart(ringkas, "detik", "Median waktu per run", "detik"), width="stretch")

    tabel = pd.DataFrame({
        "Metode": ["MILP", *ringkas["metode"]],
        "Memenuhi semua aturan": ["Ya", *[f"{a} dari {b} run" for a, b in zip(ringkas["feasible"], ringkas["jumlah"])]],
        "Selisih median": ["0 %", *[f"{num(x)} %" for x in ringkas["median"]]],
        "Selisih terbaik": ["0 %", *[f"{num(x)} %" for x in ringkas["terbaik"]]],
        "Selisih terburuk": ["0 %", *[f"{num(x)} %" for x in ringkas["terburuk"]]],
        "Waktu": [f"{num(x)} detik" for x in [MILP_SECONDS[age], *ringkas["detik"]]],
    })
    st.dataframe(tabel, hide_index=True, height="content")
    st.caption(
        "Selisih (%) = (biaya metode - biaya MILP) / biaya MILP x 100, dihitung dari biaya bahan tanpa minyak goreng "
        "dan hanya dari run yang memenuhi semua aturan. Tiap metode dijalankan 30 kali dengan 1.000.000 evaluasi per "
        "run. Waktunya hanya berlaku untuk komputer yang dipakai di eksperimen."
    )

# ==== Sebaran hasil ====

with tab_sebaran:
    batas = st.slider("Selisih yang masih dianggap dekat dengan optimal (%)", 1, 50, 10)
    if metode:
        for kolom, a in zip(st.columns(len(metode)), metode):
            d = data[data["metode"] == a]
            # run yang gagal memenuhi aturan dihitung tidak dekat
            dekat = int((d["selisih_MILP_pct"] <= batas).sum())
            kolom.metric(a, f"{dekat} dari {len(d)} run", border=True, help=f"Selisihnya paling banyak {batas} %.")

        # titik digeser sedikit supaya tidak bertumpuk
        titik = data[data["feasible"]].copy()
        titik["geser"] = np.random.default_rng(0).uniform(-1, 1, len(titik))
        titik["teks_selisih"] = [f"{num(x)} %" for x in titik["selisih_MILP_pct"]]
        titik["teks_biaya"] = titik["biaya"].map(M.rp)
        sumbu_x = alt.X(
            "selisih_MILP_pct:Q",
            title="Selisih biaya dari MILP (%), skala log",
            scale=alt.Scale(type="symlog", constant=10, domain=[0, 300]),
            axis=alt.Axis(values=[0, 5, 10, 20, 50, 100, 200, 300]),
        )
        sumbu_y = alt.Y("metode:N", title=None, sort=ALGOS)
        sebar = alt.Chart(titik).mark_circle(size=70, opacity=0.75).encode(
            x=sumbu_x,
            y=sumbu_y,
            yOffset=alt.YOffset("geser:Q", scale=alt.Scale(domain=[-2, 2])),
            color=COLOR,
            tooltip=[
                alt.Tooltip("metode:N", title="Metode"),
                alt.Tooltip("seed:Q", title="Seed"),
                alt.Tooltip("teks_selisih:N", title="Selisih"),
                alt.Tooltip("teks_biaya:N", title="Biaya per hari"),
            ],
        )
        tengah = titik.groupby("metode", as_index=False)["selisih_MILP_pct"].median()
        median = alt.Chart(tengah).mark_tick(size=60, thickness=3, color="white").encode(x=sumbu_x, y=sumbu_y)
        garis = alt.Chart(pd.DataFrame({"x": [batas]})).mark_rule(color="gray", strokeDash=[4, 3]).encode(x="x:Q")
        st.altair_chart((sebar + median + garis).properties(height=90 + 90 * len(metode)), width="stretch")
        gagal = int((~data["feasible"]).sum())
        st.caption(
            "Satu titik adalah satu run. Garis putih adalah median, dan garis putus-putus adalah batas dari slider. "
            f"Run yang tidak memenuhi semua aturan tidak digambar ({gagal} run)."
        )
    else:
        st.markdown("Pilih minimal satu metode.")

# ==== Uji statistik ====

with tab_uji:
    st.markdown(
        "Hasil GA, BPSO, dan PSO bergantung pada angka acak. Uji ini mengecek apakah perbedaannya nyata atau bisa saja "
        "kebetulan. MILP tidak diuji karena hasilnya selalu sama."
    )
    uji = run_tests(age)
    for kolom, r in zip(st.columns(3), uji.itertuples()):
        beda = r.p_holm < ALPHA
        with kolom.container(border=True, height="stretch"):
            st.metric(f"{r.a} vs {r.b}", f"{r.menang} lebih baik" if beda else "Seri")
            st.markdown(
                "Perbedaannya signifikan." if beda
                else "Perbedaannya belum terbukti, bukan berarti pasti sama."
            )
            st.caption(f"p-value (Holm) {p_text(r.p_holm)}")
    tabel = pd.DataFrame({
        "Pasangan": uji["a"] + " vs " + uji["b"],
        "p-value": uji["p"].map("{:.1e}".format),
        "p-value setelah Holm": uji["p_holm"].map("{:.1e}".format),
        "Kesimpulan": np.where(uji["p_holm"] < ALPHA, uji["menang"] + " lebih baik", "Seri"),
    })
    st.dataframe(tabel, hide_index=True, height="content")
    st.caption(
        "Uji Mann-Whitney U dua arah pada peringkat 30 run tiap metode. Run yang memenuhi semua aturan selalu di atas "
        "yang tidak, lalu diurutkan dari yang termurah. P-value dikoreksi dengan Holm karena ada 3 pasangan. Bedanya "
        "signifikan kalau p-value di bawah 0,05. Ketiga pasangan selalu ditampilkan, tidak ikut filter metode."
    )

# ==== Parameter ====

with tab_param:
    a = st.segmented_control("Parameter untuk metode", ALGOS, default="GA", required=True)
    daftar = PARAMS[a]
    tuned = M.TUNED[a.lower()]
    tuning = load_tuning().query("metode == @a").copy()
    pemenang = tuning.loc[tuning["peringkat"].idxmin(), "config"]

    # nilai parameter untuk ditampilkan, bilangan bulat tanpa koma
    def nilai(x):
        return x if isinstance(x, str) else f"{x:g}".replace(".", ",")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(f"**Setelan final {a}**")
        tabel = pd.DataFrame({
            "Parameter": [nama for _, nama, _ in daftar],
            "Nilai": [nilai(tuned[kolom]) for kolom, _, _ in daftar],
            "Arti": [arti for _, _, arti in daftar],
        })
        st.dataframe(tabel, hide_index=True, height="content")
    with c2:
        st.markdown("**Hasil tuning, 40 konfigurasi acak**")
        nama_param = {kolom: nama for kolom, nama, _ in daftar}
        sumbu = st.selectbox("Lihat pengaruh parameter", list(nama_param), format_func=nama_param.get)
        tuning["status"] = np.where(tuning["config"] == pemenang, "terpilih", "lainnya")
        tuning["teks_selisih"] = [f"{num(x)} %" for x in tuning["selisih"]]
        tuning["teks_feasible"] = [f"{x:.0f} %" for x in tuning["feasible"]]
        # nilai yang pilihannya sedikit digambar sebagai kategori
        jenis = "O" if tuning[sumbu].nunique() <= 6 else "Q"
        skala = alt.Undefined if jenis == "O" else alt.Scale(zero=False)
        grafik = alt.Chart(tuning).mark_circle(opacity=0.85).encode(
            x=alt.X(f"{sumbu}:{jenis}", title=nama_param[sumbu], scale=skala, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("selisih:Q", title="Median selisih dari MILP (%)"),
            color=alt.Color(
                "status:N",
                title=None,
                scale=alt.Scale(domain=["terpilih", "lainnya"], range=["#d95926", "#7d8590"]),
                legend=alt.Legend(orient="top"),
            ),
            size=alt.Size("status:N", scale=alt.Scale(domain=["terpilih", "lainnya"], range=[220, 70]), legend=None),
            order=alt.Order("status:N", sort="ascending"),
            tooltip=[
                alt.Tooltip("config:N", title="Konfigurasi"),
                alt.Tooltip("teks_selisih:N", title="Median selisih"),
                alt.Tooltip("teks_feasible:N", title="Run yang memenuhi aturan"),
                *[alt.Tooltip(f"{kolom}:N", title=nama) for kolom, nama, _ in daftar],
            ],
        )
        st.altair_chart(grafik.properties(height=340), width="stretch")
    st.caption(
        "Satu titik adalah satu konfigurasi, dijalankan 20 kali (10 seed di kedua umur), jadi bagian ini tidak ikut "
        "filter di atas. Yang dipilih adalah konfigurasi dengan median peringkat terbaik, bukan median selisih "
        "terkecil. Peringkat ikut menghitung run yang tidak memenuhi aturan. Beberapa parameter diubah sekaligus di tiap "
        "konfigurasi, jadi grafik ini menunjukkan pola, bukan pengaruh satu parameter saja."
    )
