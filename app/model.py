# Model menu StunCare buat aplikasi
# Modelnya sama dengan notebooks/stuncare_skripsi.ipynb (#5.2 sampai #5.4), ditambah fitur aplikasi:
# anggaran, bahan wajib, bahan yang dihindari, dan beberapa pilihan menu
# Data dan angkanya dibaca dari notebooks/output/app/ (hasil ekspor notebook #8)

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

APP_DATA = Path(__file__).resolve().parents[1] / "notebooks" / "output" / "app"
CFG = json.loads((APP_DATA / "model_config.json").read_text(encoding="utf-8"))
FOODS = pd.read_csv(APP_DATA / "model_data.csv")

AKG = pd.DataFrame(CFG["AKG"])
AGES = list(AKG.columns)
UPPER_LIMITS = CFG["UPPER_LIMITS"]
POSITION_MIN_G = CFG["POSITION_MIN_G"]
NO_REPEAT_POSITIONS = CFG["NO_REPEAT_POSITIONS"]
STEP_G = CFG["STEP_G"]
ENERGY_MAX_PCT = CFG["ENERGY_MAX_PCT"]
OIL = CFG["OIL"]
OIL_DAILY = pd.Series(OIL["gizi_per_hari"])
OIL_COST = OIL["rupiah_per_hari"]
MAX_EVALS = CFG["MAX_EVALS"]
TUNED = CFG["TUNED"]

# zat gizi yang punya batas minimum, batas atas, dan gabungan semuanya
MIN_NUTS = [c for c in AKG.index if c not in CFG["NOT_MIN_CONSTRAINT"]]
UL_NUTS = list(CFG["UL_BY_COL"])
MODEL_NUTS = list(AKG.index) + [c for c in UL_NUTS if c not in AKG.index]

# 17 posisi menu dalam 1 hari
POSITIONS = [(waktu, pos) for waktu, isi in CFG["SLOT_TEMPLATE"] for pos in isi]

# toleransi pembulatan komputer, violation sampai angka ini dianggap 0
TOL = 1e-9

# jumlah menu paling banyak di aplikasi, kenapa 10:
# - tiap menu dihitung sendiri, jadi makin banyak menu makin lama nunggunya
#   anggaran Rp 100.000 (1-3 tahun): 10 menu 36 detik, minta 50 menu 139 detik dan yang keluar cuma 32
# - 10 menu itu sudah memuat 104 jenis lauk, sayur, dan buah, hitungannya ada di count_foods
MAX_MENUS = 10

# rentang slider anggaran per hari (Rp), kenapa pakai rentang:
# - supaya pengguna gak bisa mengisi anggaran yang pasti gagal, ini prinsip error prevention dan constraints
#   dari Nielsen Norman Group: https://www.nngroup.com/articles/slips/
# - paling kecil = batas porsi Rp 14.783 (1-3 tahun) dan Rp 13.147 (4-6 tahun), dibulatkan ke atas
# - paling besar Rp 60.000, soalnya waktu dicoba sampai Rp 100.000 menu termahalnya cuma Rp 57.584 (1-3 tahun)
# - kalau ada bahan yang dihindari atau diwajibkan, batas porsinya bisa naik, jadi pesan anggaran kurang tetap dipakai
MIN_BUDGET = {"1-3": 15_000, "4-6": 14_000}
MAX_BUDGET = 60_000
BUDGET_STEP = 1_000

# bagian menu yang sebaiknya beda antar pilihan menu
DIFFER_DEFAULT = ["lauk_hewani", "lauk_nabati", "sayur", "buah"]

# berat telur tanpa cangkang per butir (g), hasil penimbangan
EGG_G = {"HR011": 8.92, "HR002": 54.7, "HR001": 35.3, "HR008": 60.7}

PART_LABEL = {
    "pokok": "Makanan pokok",
    "lauk_hewani": "Lauk hewani",
    "lauk_nabati": "Lauk nabati",
    "sayur": "Sayur",
    "buah": "Buah",
}

NUT_LABEL = {
    "energi_kkal": "Energi (kkal)",
    "protein_g": "Protein (g)",
    "lemak_g": "Lemak (g)",
    "karbohidrat_g": "Karbohidrat (g)",
    "serat_g": "Serat (g)",
    "kalsium_mg": "Kalsium (mg)",
    "fosfor_mg": "Fosfor (mg)",
    "besi_mg": "Besi (mg)",
    "natrium_mg": "Natrium (mg)",
    "kalium_mg": "Kalium (mg)",
    "tembaga_mg": "Tembaga (mg)",
    "seng_mg": "Seng (mg)",
    "vitamin_a_re": "Vitamin A (mcg RE)",
    "thiamin_mg": "Thiamin (mg)",
    "riboflavin_mg": "Riboflavin (mg)",
    "niasin_mg": "Niasin (mg)",
    "vitamin_c_mg": "Vitamin C (mg)",
    "retinol_mcg": "Vitamin A, retinol (mcg)",
}

# ==== Fungsi kecil ====

# format rupiah, contoh Rp 17.579
def rp(x):
    return f"Rp {x:,.0f}".replace(",", ".")

# nama zat gizi tanpa satuan
def nut_name(c):
    return NUT_LABEL[c].split(" (")[0]

# kelompok umur AKG, 12-47 bulan masuk 1-3 th dan 48-59 bulan masuk 4-6 th
def age_group(months):
    return "1-3" if months < 48 else "4-6"

# nomor posisi (0-16) untuk jenis posisi tertentu
def position_index(names):
    return [q for q, (waktu, pos) in enumerate(POSITIONS) if pos in names]

Q_ANIMAL = position_index(["lauk_hewani"])
Q_PLANT = position_index(["lauk_nabati"])

# lauk hewani pertama dan kedua di tiap makan berat
ANIMAL_PAIRS = list(zip(Q_ANIMAL[::2], Q_ANIMAL[1::2]))

# ==== Problem menu 1 hari (#5.2) ====

# semua angka yang dibutuhkan untuk menyusun menu satu kelompok umur
# must = kode bahan yang wajib ada, once = posisi tambahan yang bahannya gak boleh diulang
class DayProblem:
    def __init__(self, age, data=FOODS, must=(), once=()):
        self.age = age
        self.data = data.reset_index(drop=True)
        self.posisi = self.data["posisi"].to_numpy()
        self.must = self.data["kode"].isin(must).to_numpy()
        self.no_repeat = [*NO_REPEAT_POSITIONS, *once]

        # gizi dan harga per gram, gizi kosong dihitung 0
        self.A = self.data[MODEL_NUTS].fillna(0.0).to_numpy(float) / 100
        self.price = self.data["harga_per_100g_bdd"].to_numpy(float) / 100

        # target minimum dan batas atas setelah dikurangi minyak
        energi = AKG.at["energi_kkal", age]
        self.min_idx = [MODEL_NUTS.index(c) for c in MIN_NUTS]
        self.ul_idx = [MODEL_NUTS.index(c) for c in UL_NUTS]
        self.e_idx = MODEL_NUTS.index("energi_kkal")
        self.akg = AKG.loc[MIN_NUTS, age].to_numpy(float)
        self.oil = OIL_DAILY[MIN_NUTS].to_numpy(float)
        self.T = self.akg - self.oil
        self.U = np.array([UPPER_LIMITS[age][c] - OIL_DAILY[c] for c in UL_NUTS])
        self.E_max = ENERGY_MAX_PCT / 100 * energi - OIL_DAILY["energi_kkal"]

        # berat minimum dan maksimum dalam kelipatan 5 g
        gmin = self.data["posisi"].map(POSITION_MIN_G).to_numpy(float)
        kcal_per_g = self.data["energi_kkal"].to_numpy(float) / 100
        gmax = energi / np.maximum(kcal_per_g, 1e-9)
        self.kmin = np.ceil(gmin / STEP_G - 1e-9)
        self.kmax = np.maximum(np.ceil(gmax / STEP_G - 1e-9), self.kmin)

        # pilihan bahan tiap posisi, urutannya ikut TKPI
        self.cand = [np.where(self.posisi == pos)[0] for waktu, pos in POSITIONS]

        # jenis lauk hewani ditulis sebagai angka, selain lauk hewani -1
        self.kind, self.kinds = pd.factorize(self.data["jenis_hewani"], sort=True)

        # cuma dipakai metaheuristik, budget = anggaran bahan
        # soft_akg = True kalau anggarannya kurang buat memenuhi AKG
        self.budget = None
        self.soft_akg = False

        # aturan variasi, kosong buat menu pertama
        # shown = bahan yang udah pernah muncul, previous = bahan di tiap menu sebelumnya
        self.shown = np.zeros(len(self.data), bool)
        self.previous = []

# ubah angka 0-1 jadi pilihan bahan
def pick(z, options):
    i = (z * len(options)).astype(int)
    return options[np.minimum(i, len(options) - 1)]

# ubah gen jadi bahan (F) dan berat dalam gram (G)
def decode(prob, Z):
    Z = np.clip(Z, 0.0, 1.0).reshape(len(Z), len(POSITIONS), 2)
    F = np.empty((len(Z), len(POSITIONS)), int)

    # gen pertama: pilih bahan
    for q, options in enumerate(prob.cand):
        F[:, q] = pick(Z[:, q, 0], options)

    # lauk hewani kedua dipilih dari jenis lain
    for q1, q2 in ANIMAL_PAIRS:
        first_kind = prob.kind[F[:, q1]]
        options = prob.cand[q2]
        for k in range(len(prob.kinds)):
            rows = first_kind == k
            F[rows, q2] = pick(Z[rows, q2, 0], options[prob.kind[options] != k])

    # gen kedua: pilih berat
    n_steps = prob.kmax[F] - prob.kmin[F] + 1
    step = np.clip(np.ceil(Z[:, :, 1] * n_steps), 1, n_steps)
    G = STEP_G * (prob.kmin[F] - 1 + step)
    return F, G

# hitung biaya dan violation (0 = tidak melanggar), satu baris per menu
def evaluate_plan(prob, F, G):
    intake = np.einsum("pq,pqn->pn", G, prob.A[F])
    cost = (G * prob.price[F]).sum(axis=1)

    # gizi kurang dari target atau lewat batas atas
    short = np.maximum(0.0, prob.T - intake[:, prob.min_idx]) / prob.T
    over = np.maximum(0.0, intake[:, prob.ul_idx] - prob.U) / prob.U
    over_energy = np.maximum(0.0, intake[:, prob.e_idx] - prob.E_max) / prob.E_max

    # dua lauk hewani dalam satu makan jenisnya sama
    same_kind = np.zeros(len(F))
    for q1, q2 in ANIMAL_PAIRS:
        same_kind += prob.kind[F[:, q1]] == prob.kind[F[:, q2]]

    # bahan yang berulang
    S = np.sort(F[:, position_index(prob.no_repeat)], axis=1)
    repeat = (S[:, 1:] == S[:, :-1]).sum(axis=1)

    # lauk hewani kurang dari lauk nabati
    nabati = G[:, Q_PLANT].sum(axis=1)
    animal_short = np.maximum(0.0, nabati - G[:, Q_ANIMAL].sum(axis=1)) / nabati

    violation = over.sum(axis=1) + over_energy + same_kind + repeat + animal_short

    # bahan wajib yang belum masuk, dan menu yang sama persis dengan menu sebelumnya
    for i in np.where(prob.must)[0]:
        violation = violation + (F != i).all(axis=1)
    for menu in prob.previous:
        violation = violation + menu[F].all(axis=1)
    if prob.budget is not None:
        violation = violation + np.maximum(0.0, cost - prob.budget) / prob.budget

    # urutannya sama dengan MILP: bahan lama sesedikit mungkin dulu, baru biaya
    # satu bahan lama dihitung Rp 1 juta, jadi selalu lebih berat dari biaya menu
    old = prob.shown[F].sum(axis=1)

    # anggaran kurang: % AKG terendah paling tinggi, lalu total kekurangan gizi, lalu bahan lama, lalu biaya
    if prob.soft_akg:
        pct = np.minimum(1.0, (intake[:, prob.min_idx] + prob.oil) / prob.akg)
        cost = 1e4 * (1 - pct.min(axis=1)) + (1 - pct).sum(axis=1) + 1e-3 * cost / prob.budget + 1e-3 * old
    else:
        cost = cost + 1e6 * old
        violation = violation + short.sum(axis=1)
    return cost, violation

# tabel isi satu menu
def menu_table(prob, F, G):
    data = prob.data.loc[F].reset_index(drop=True)
    return pd.DataFrame({
        "waktu_makan": [waktu for waktu, pos in POSITIONS],
        "posisi": [pos for waktu, pos in POSITIONS],
        "kode": data["kode"],
        "nama_bahan": data["nama_bahan"],
        "gram_dimakan": G,
        "gram_beli": (G / (data["bdd_persen"] / 100)).round(1),
        "rupiah": (G * prob.price[F]).round(0),
    })

# tabel asupan (bahan + minyak) dibanding AKG dan batas atas
def nutrient_table(prob, F, G):
    tabel = pd.DataFrame({"total": G @ prob.A[F]}, index=MODEL_NUTS)
    tabel["total"] += OIL_DAILY
    tabel["AKG"] = AKG[prob.age]
    tabel["pct_AKG"] = 100 * tabel["total"] / tabel["AKG"]
    tabel["batas_atas"] = pd.Series(UPPER_LIMITS[prob.age])
    tabel.loc["energi_kkal", "batas_atas"] = ENERGY_MAX_PCT / 100 * AKG.at["energi_kkal", prob.age]
    return tabel

# ==== MILP (#5.3) ====

# semua MILP dihitung di satu thread yang sama
# Streamlit membuat thread baru tiap tombol ditekan, dan solver-nya bisa bikin app macet waktu thread itu ditutup
SOLVER = ThreadPoolExecutor(max_workers=1)

# susun constraint MILP, u = berapa posisi yang diisi bahan, y = berat / 5 g
# z dan s cuma kepakai kalau anggaran kurang, z = % AKG terendah dan s = kekurangan tiap zat gizi
def milp_constraints(prob, akg_mode):
    n_min = len(MIN_NUTS)

    def batas(u, y, lo, hi, z=0, s=0):
        z = np.zeros((len(y), 1)) + z
        s = np.zeros((len(y), n_min)) + s
        return LinearConstraint(np.hstack([u, y, z, s]), lo, hi)

    posisi = np.array([prob.posisi == pos for pos in POSITION_MIN_G], float)
    jenis = 1.0 * (prob.kind == np.arange(len(prob.kinds))[:, None])
    per_hari = [len(position_index([pos])) for pos in POSITION_MIN_G]
    selisih = 1.0 * (prob.posisi == "lauk_hewani") - (prob.posisi == "lauk_nabati")
    satu = np.eye(len(prob.data))
    gizi = prob.A.T * STEP_G
    gizi_min = gizi[prob.min_idx]
    gizi_max = gizi[prob.ul_idx]
    energi = gizi[[prob.e_idx]]

    constraints = [
        # setiap posisi harus terisi
        batas(posisi, 0 * posisi, per_hari, per_hari),
        # tiap jenis lauk hewani maksimal 3 kali
        batas(jenis, 0 * jenis, -np.inf, len(ANIMAL_PAIRS)),
        # berat di antara minimum dan maksimum
        batas(satu * prob.kmin, -satu, -np.inf, 0),
        batas(satu * -prob.kmax, satu, -np.inf, 0),
        # batas atas gizi dan energi
        batas(0 * gizi_max, gizi_max, -np.inf, prob.U),
        batas(0 * energi, energi, -np.inf, prob.E_max),
        # lauk hewani >= lauk nabati
        batas(0 * selisih[None], selisih[None], 0, np.inf),
    ]

    # AKG wajib terpenuhi
    if akg_mode == "wajib":
        constraints.append(batas(0 * gizi_min, gizi_min, prob.T, np.inf))

    # AKG dipenuhi sebisanya
    if akg_mode == "sebisanya":
        pct = gizi_min / prob.akg[:, None]
        pct_oil = prob.oil / prob.akg
        constraints.append(batas(0 * pct, pct, -pct_oil, np.inf, z=-1))
        constraints.append(batas(0 * pct, pct, 1 - pct_oil, np.inf, s=np.eye(n_min)))
    return constraints

# ubah hasil solver (u dan y) jadi menu 17 posisi
def milp_to_menu(prob, u, y):
    F = np.empty(len(POSITIONS), int)
    G = np.empty(len(POSITIONS))
    for pos in POSITION_MIN_G:
        # bagi berat bahan yang dipakai lebih dari sekali
        parts = []
        for i in np.where((prob.posisi == pos) & (u > 0))[0]:
            for s in range(u[i]):
                step = y[i] // u[i] + (s < y[i] % u[i])
                parts.append((i, STEP_G * step))

        # atur lauk hewani supaya tiap makan berisi 2 jenis yang beda
        if pos == "lauk_hewani":
            parts.sort(key=lambda part: (prob.kind[part[0]], part[0]))
            parts[::2], parts[1::2] = parts[:3], parts[3:]

        for q, (i, gram) in zip(position_index([pos]), parts):
            F[q] = i
            G[q] = gram
    return F, G

# cari menu termurah, hasilnya None kalau menunya gak ada
# akg_mode    : "wajib" = AKG harus 100 %, "sebisanya" = anggaran kurang, "bebas" = AKG gak dilihat
# budget      : anggaran bahan (belum termasuk minyak)
# prefer_new  : kode bahan yang udah pernah muncul, dipakai sesedikit mungkin
# differ_from : menu sebelumnya, menu baru minimal punya satu bahan yang beda
# maximize    : zat gizi yang mau dibuat setinggi mungkin, biaya gak dilihat
def solve_milp(prob, akg_mode="wajib", budget=None, prefer_new=(), differ_from=(), maximize=None):
    n = len(prob.data)
    kode = prob.data["kode"]

    # satu baris koefisien untuk semua variabel
    def baris(u=0, y=0, z=0, s=0):
        return np.concatenate([np.zeros(n) + u, np.zeros(n) + y, [z], np.zeros(len(MIN_NUTS)) + s])

    biaya = baris(y=prob.price * STEP_G)
    constraints = milp_constraints(prob, akg_mode)
    if budget is not None:
        constraints.append(LinearConstraint(biaya, -np.inf, budget))
    for menu in differ_from:
        constraints.append(LinearConstraint(baris(u=~kode.isin(menu)), 1, np.inf))

    # bahan wajib minimal dipakai 1 kali, yang gak boleh diulang maksimal 1 kali
    max_use = np.where(np.isin(prob.posisi, prob.no_repeat), 1, 3)
    bounds = Bounds(baris(u=prob.must), baris(u=max_use, y=max_use * prob.kmax, z=1, s=1))

    # objective dikerjakan berurutan, hasil yang sebelumnya dikunci jadi constraint
    objectives = []
    if akg_mode == "sebisanya":
        objectives += [baris(z=-1), baris(s=1)]
    if len(prefer_new):
        objectives.append(baris(u=kode.isin(prefer_new)))
    if maximize:
        objectives.append(baris(y=-prob.A[:, MODEL_NUTS.index(maximize)] * STEP_G))
    else:
        objectives.append(biaya)

    optimal = True
    for objective in objectives:
        res = SOLVER.submit(
            milp,
            objective,
            constraints=constraints,
            integrality=baris(u=1, y=1),
            bounds=bounds,
            options={"time_limit": 60},
        ).result()
        if res.x is None:
            return None
        optimal = optimal and res.status == 0
        nilai = objective @ res.x
        constraints.append(LinearConstraint(objective, -np.inf, nilai + 1e-6 * max(1, abs(nilai))))

    x = np.round(res.x[:2 * n]).astype(int)
    F, G = milp_to_menu(prob, x[:n], x[n:])
    return make_result(prob, F, G, optimal)

# hasil satu menu, min_pct = % AKG terendah dari semua zat gizi yang punya batas minimum
def make_result(prob, F, G, optimal):
    pct = nutrient_table(prob, F, G).loc[MIN_NUTS, "pct_AKG"]
    return {
        "ok": True,
        "prob": prob,
        "F": F,
        "G": G,
        "cost": float((G * prob.price[F]).sum()),
        "min_pct": min(float(pct.min()), 100.0),
        "optimal": optimal,
    }

# ==== PSO, GA, dan BPSO (#5.4) ====

# aturan Deb: urutkan menu dari yang terbaik
def deb_order(cost, violation):
    infeasible = violation > TOL
    score = np.where(infeasible, violation, cost)
    return np.lexsort((score, infeasible))

# aturan Deb: apakah menu a lebih baik dari menu b
def deb_better(cost_a, viol_a, cost_b, viol_b):
    a_ok = viol_a <= TOL
    b_ok = viol_b <= TOL
    only_a = a_ok & ~b_ok
    cheaper = a_ok & b_ok & (cost_a < cost_b)
    less_violation = ~a_ok & ~b_ok & (viol_a < viol_b)
    return only_a | cheaper | less_violation

# menyimpan menu terbaik selama satu run
class Tracker:
    def __init__(self, prob, max_evals):
        self.prob = prob
        self.max_evals = max_evals
        self.n_evals = 0
        self.Z, self.cost, self.violation = None, np.inf, np.float64(np.inf)

    # nilai semua menu di populasi, lalu perbarui menu terbaik
    def evaluate(self, Z):
        cost, violation = evaluate_plan(self.prob, *decode(self.prob, Z))
        i = deb_order(cost, violation)[0]
        if deb_better(cost[i], violation[i], self.cost, self.violation):
            self.Z, self.cost, self.violation = Z[i].copy(), cost[i], violation[i]
        self.n_evals += len(Z)
        return cost, violation

    def done(self):
        return self.n_evals >= self.max_evals

    # menu terbaik, None kalau masih ada constraint yang dilanggar
    def result(self):
        if self.violation > TOL:
            return None
        F, G = decode(self.prob, self.Z[None])
        return make_result(self.prob, F[0], G[0], optimal=False)

N_GENES = 2 * len(POSITIONS)

def run_pso(prob, seed, max_evals, pop, w_max, w_min, c1, c2, vmax_frac):
    rng = np.random.default_rng(seed)
    tracker = Tracker(prob, max_evals)
    iters = int(np.ceil((max_evals - pop) / pop))

    # posisi dan velocity awal
    Z = rng.uniform(size=(pop, N_GENES))
    V = rng.uniform(-vmax_frac, vmax_frac, size=Z.shape)
    cost, violation = tracker.evaluate(Z)
    best_Z, best_cost, best_viol = Z.copy(), cost.copy(), violation.copy()

    for t in range(iters):
        # inertia weight turun dari w_max ke w_min
        w = w_max - (w_max - w_min) * t / (iters - 1)
        r1 = rng.uniform(size=Z.shape)
        r2 = rng.uniform(size=Z.shape)

        # update velocity dan posisi
        V = w * V + c1 * r1 * (best_Z - Z) + c2 * r2 * (tracker.Z - Z)
        V = np.clip(V, -vmax_frac, vmax_frac)
        Z = np.clip(Z + V, 0.0, 1.0)
        cost, violation = tracker.evaluate(Z)

        # update personal best tiap particle
        better = deb_better(cost, violation, best_cost, best_viol)
        best_Z[better] = Z[better]
        best_cost[better] = cost[better]
        best_viol[better] = violation[better]
    return tracker.result()

# pilih parent dengan tournament selection
def tournament(cost, violation, rng, k):
    pop = len(cost)
    rank = np.empty(pop, int)
    rank[deb_order(cost, violation)] = np.arange(pop)
    peserta = rng.integers(0, pop, size=(pop, k))
    pemenang = np.argmin(rank[peserta], axis=1)
    return peserta[np.arange(pop), pemenang]

# crossover: gabungkan gen dua parent
def crossover(P1, P2, pc, rng, kind):
    pop, n = P1.shape
    if kind == "uniform":
        from_p2 = rng.uniform(size=(pop, n)) < 0.5
    else:
        titik = rng.integers(1, n, size=(pop, 1))
        from_p2 = np.arange(n) >= titik
    jadi = rng.uniform(size=(pop, 1)) < pc
    return np.where(from_p2 & jadi, P2, P1)

# mutation: tambah angka random dari distribusi normal pada sebagian gen
def mutate(Z, pm, sigma, rng):
    kena = rng.uniform(size=Z.shape) < pm
    noise = rng.normal(0.0, sigma, size=Z.shape)
    return np.clip(np.where(kena, Z + noise, Z), 0.0, 1.0)

def run_ga(
    prob, seed, max_evals,
    pop, pc, pm_genes, sigma, tournament_k, elitism, crossover_kind,
):
    rng = np.random.default_rng(seed)
    tracker = Tracker(prob, max_evals)
    Z = rng.uniform(size=(pop, N_GENES))
    cost, violation = tracker.evaluate(Z)

    while not tracker.done():
        # selection, crossover, dan mutation
        parents = Z[tournament(cost, violation, rng, tournament_k)]
        partners = np.roll(parents, -1, axis=0)
        children = crossover(parents, partners, pc, rng, crossover_kind)
        children = mutate(children, pm_genes / N_GENES, sigma, rng)

        # elitism: menu terbaik dibawa ke generasi berikutnya
        elite = deb_order(cost, violation)[:elitism]
        children[rng.choice(pop, size=elitism, replace=False)] = Z[elite]
        Z = children
        cost, violation = tracker.evaluate(Z)
    return tracker.result()

# jumlah bit per gen harus cukup untuk pilihan terbanyak (bahan atau berat)
def count_bits():
    max_choices = 0
    for age in AGES:
        prob = DayProblem(age)
        n_foods = max(len(options) for options in prob.cand)
        n_weights = int((prob.kmax - prob.kmin + 1).max())
        max_choices = max(max_choices, n_foods, n_weights)
    return int(np.ceil(np.log2(max_choices)))

BITS = count_bits()

# ubah bit jadi angka 0-1
def bits_to_genes(X):
    bobot = 2.0 ** np.arange(BITS - 1, -1, -1)
    angka = X.reshape(len(X), N_GENES, BITS) @ bobot
    return (angka + 0.5) / 2**BITS

def run_bpso(prob, seed, max_evals, pop, c1, c2, vmax):
    rng = np.random.default_rng(seed)
    tracker = Tracker(prob, max_evals)

    # bit dan velocity awal
    X = (rng.uniform(size=(pop, N_GENES * BITS)) < 0.5).astype(float)
    V = rng.uniform(-vmax, vmax, size=X.shape)
    cost, violation = tracker.evaluate(bits_to_genes(X))
    best_X, best_cost, best_viol = X.copy(), cost.copy(), violation.copy()

    while not tracker.done():
        # global best
        g = deb_order(best_cost, best_viol)[0]
        r1 = rng.uniform(size=X.shape)
        r2 = rng.uniform(size=X.shape)
        V = V + c1 * r1 * (best_X - X) + c2 * r2 * (best_X[g] - X)
        V = np.clip(V, -vmax, vmax)

        # bit bernilai 1 dengan peluang sigmoid(V)
        peluang = 1.0 / (1.0 + np.exp(-V))
        X = (rng.uniform(size=X.shape) < peluang).astype(float)
        cost, violation = tracker.evaluate(bits_to_genes(X))

        # update personal best tiap particle
        better = deb_better(cost, violation, best_cost, best_viol)
        best_X[better] = X[better]
        best_cost[better] = cost[better]
        best_viol[better] = violation[better]
    return tracker.result()

RUNNERS = {"pso": run_pso, "ga": run_ga, "bpso": run_bpso}

# ==== Fungsi untuk aplikasi ====

# buat satu menu untuk 1 hari, budget udah termasuk minyak goreng
# anggaran cukup  : menu termurah yang memenuhi AKG
# anggaran kurang : menu dengan gizi terbaik dalam anggaran (short = True)
#
# kenapa ada dua batas anggaran (dihitung MILP, sudah termasuk minyak goreng):
# 1. batas porsi = biaya termurah buat mengisi semua posisi makan dengan porsi minimum, AKG belum dilihat
#    Rp 14.783 (1-3 tahun) dan Rp 13.147 (4-6 tahun), di bawah ini menu sehari memang gak bisa disusun
# 2. batas gizi = biaya termurah yang memenuhi 100 % AKG
#    Rp 17.579 (1-3 tahun) dan Rp 16.627 (4-6 tahun)
# di antara dua batas itu menunya bisa disusun tapi AKG belum terpenuhi, jadi yang dicari gizi terbaik
# semua angka ini ikut harga dan data gizi bahan, kalau datanya ganti angkanya ikut berubah
def solve_day(
    age, algo="milp", avoid=(), must=(), once=(), budget=None,
    seed=0, max_evals=MAX_EVALS, prefer_new=(), differ_from=(),
):
    data = FOODS[~FOODS["kode"].isin(avoid) | FOODS["kode"].isin(must)]

    # menu termurah yang memenuhi AKG, anggaran belum dilihat
    prob = DayProblem(age, data, must, once)
    r = solve_milp(prob)
    if r is None:
        return {"ok": False, "message": explain_infeasible(prob)}
    min_cost = r["cost"] + OIL_COST
    short = budget is not None and min_cost > budget
    food_budget = None if budget is None else budget - OIL_COST

    info = {"min_cost": min_cost, "short": short, "failed": False}

    # anggaran kurang dan porsi minimum aja gak cukup, jadi menunya memang gak bisa disusun
    if short:
        porsi_kecil = solve_milp(prob, akg_mode="bebas")["cost"] + OIL_COST
        if porsi_kecil > budget:
            message = (
                f"Anggaran {rp(budget)} tidak cukup untuk menyusun menu dengan porsi minimum (paling murah "
                f"{rp(porsi_kecil)}, itu pun belum memenuhi AKG). Menu yang memenuhi AKG mulai {rp(min_cost)} per hari."
            )
            return {**info, "ok": False, "message": message}

    if algo == "milp":
        # cari lagi kalau anggarannya kurang atau menunya harus beda dari yang sebelumnya
        if short or len(prefer_new) or len(differ_from):
            r = solve_milp(prob, "sebisanya" if short else "wajib", food_budget, prefer_new, differ_from)
        if r is None:
            return {**info, "ok": False, "message": "Tidak ada menu lain yang memenuhi semua aturan (dibuktikan MILP)."}
        return {**r, **info}

    # metaheuristik, kalau gagal ya gagal, gak diganti hasil MILP
    prob.budget = food_budget
    prob.soft_akg = short
    prob.shown = prob.data["kode"].isin(prefer_new).to_numpy()
    prob.previous = [prob.data["kode"].isin(menu).to_numpy() for menu in differ_from]
    r = RUNNERS[algo](prob, seed, max_evals, **TUNED[algo])
    if r is None:
        evals = f"{max_evals:,}".replace(",", ".")
        message = f"{algo.upper()} tidak menemukan menu yang memenuhi semua aturan dalam {evals} evaluasi."
        return {**info, "ok": False, "failed": True, "message": message}
    return {**r, **info}

# jelaskan kenapa gak ada menu yang memenuhi semua constraint
# caranya tiap zat gizi dibuat setinggi mungkin, kalau masih di bawah 100 % AKG berarti bahannya memang kurang
def explain_infeasible(prob):
    saran = "Coba kurangi daftar Wajib ada atau Hindari."
    if solve_milp(prob, akg_mode="bebas") is None:
        return f"Bahan yang tersisa tidak cukup untuk menyusun menu 1 hari (dibuktikan MILP). {saran}"

    low = []
    for c in MIN_NUTS:
        r = solve_milp(prob, akg_mode="bebas", maximize=c)
        pct = nutrient_table(prob, r["F"], r["G"]).at[c, "pct_AKG"]
        if pct < 99.95:
            low.append(f"{nut_name(c)} (paling tinggi {pct:.0f} % AKG)")
    alasan = ", ".join(low) or "kombinasi beberapa zat gizi sekaligus"
    return f"Tidak ada menu yang memenuhi AKG (dibuktikan MILP). Yang tidak bisa dicukupi: {alasan}. {saran}"

# kode bahan yang dipakai di satu menu, bisa dibatasi ke posisi tertentu
def food_codes(r, parts=tuple(PART_LABEL)):
    used = r["prob"].data.loc[r["F"]]
    return set(used.loc[used["posisi"].isin(parts), "kode"])

# buat sampai n menu yang beda, berhenti kalau udah gak ada bahan baru yang bisa masuk
# message diisi kalau MILP berhenti sebelum n menu, atau kalau gak ada menu sama sekali
# n_failed = berapa kali metaheuristik gagal, menu berikutnya tetap dicari
#
# aturannya sama buat MILP, GA, BPSO, dan PSO, yang beda cuma cara mencarinya:
# - bahan lama masih boleh dipakai, tapi sesedikit mungkin
# - kalau bahan lama dilarang total, AKG susah terpenuhi karena pilihan bahannya makin sedikit
#
# cara menyebar harga menu:
# - batas harga tiap menu naik bertahap, dari biaya termurah sampai anggaran
# - di tiap batas dicari menu yang bahan barunya paling banyak dulu, baru yang termurah
# - batas ini cuma batas atas, jadi porsi gak diperbesar supaya anggaran habis
# kenapa jarak harganya tetap gak persis rata:
# - harga ikut bahan yang kepilih, bukan dipaksa sama dengan batasnya
# kenapa dulu lompat-lompat:
# - semua menu langsung boleh sampai anggaran penuh, jadi harganya gak diatur sama sekali
# kenapa anggaran besar hasilnya bisa mirip:
# - menu cuma semahal bahan yang dipakai, anggaran yang gak kepakai gak mengubah apa-apa
# kenapa minta 50 menu bisa keluar lebih sedikit:
# - tiap menu wajib bawa minimal satu bahan baru, kalau sudah gak ada yang bisa masuk ya berhenti
def alternatives(
    age, n=MAX_MENUS, differ=DIFFER_DEFAULT, algo="milp", avoid=(), must=(), once=(), budget=None, seed=0,
):
    parts = differ or list(PART_LABEL)
    menus, shown, message, min_cost, n_failed = [], set(), "", None, 0
    for k in range(n):
        previous = [food_codes(r) for r in menus]

        # batas harga bertahap kalau anggarannya cukup
        batas = budget
        if k > 0 and budget is not None and budget > min_cost:
            batas = min_cost + (budget - min_cost) * k / (n - 1)
        r = solve_day(
            age, algo, avoid, must, once, batas,
            seed=seed + k, prefer_new=shown, differ_from=previous,
        )

        # MILP: gak ada bahan baru di batas ini, coba sampai anggaran penuh
        if algo == "milp" and batas != budget and not (r["ok"] and food_codes(r, parts) - shown - set(must)):
            r = solve_day(
                age, algo, avoid, must, once, budget,
                seed=seed + k, prefer_new=shown, differ_from=previous,
            )
        if k == 0:
            min_cost = r.get("min_cost")

        # metaheuristik gagal, atau menunya gak punya bahan baru
        new = food_codes(r, parts) - shown - set(must) if r["ok"] else set()
        if algo != "milp" and (r.get("failed") or (r["ok"] and menus and not new)):
            n_failed += 1
            message = r.get("message", message)
            continue
        if not r["ok"]:
            message = r["message"]
            break
        if menus and not new:
            break
        menus.append(r)
        shown |= new

    if menus:
        message = ""
        if algo == "milp" and len(menus) < n:
            message = "Tidak ada menu lain dengan bahan baru yang sesuai anggaran dan pilihan bahan Anda."
    return menus, message, min_cost, n_failed

# jumlah bahan yang beda dari semua menu, bahan yang sama dihitung sekali
#
# kenapa cuma 104 padahal bahannya 226 (10 menu MILP, 1-3 tahun, Rp 60.000):
# - 226 = 26 pokok + 30 hewani + 26 nabati + 96 sayur + 48 buah
# - pokok gak dihitung karena boleh sama, sisanya 200
# - hewani 30, semua kepakai
# - nabati 24, mete dan wijen gak bisa masuk menu umur ini
# - sayur 30, tiap menu cuma 3
# - buah 20, tiap menu cuma 2
# - 30 + 24 + 30 + 20 = 104, jadi sudah mentok
# - bahan baru tiap menu: 14 + 12 + 11 + 12 + 11 + 10 + 10 + 8 + 8 + 8 = 104
# - di Rp 20.000 cuma 50, di Rp 100.000 tetap 104
def count_foods(menus, parts):
    return len(set().union(*[food_codes(r, parts) for r in menus]))

# perkiraan jumlah butir, cuma buat telur
def egg_pieces(kode, gram):
    if kode not in EGG_G:
        return ""
    return f"{round(gram / EGG_G[kode], 1):g}".replace(".", ",")
