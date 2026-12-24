"""Model menu StunCare untuk aplikasi.

Isinya sama dengan model di notebooks/stuncare_skripsi.ipynb (#5.2 sampai #5.4), ditambah fitur aplikasi: anggaran,
bahan wajib, bahan yang dihindari, dan menu alternatif. Data dan angka model dibaca dari notebooks/output/app/ yang
disimpan oleh notebook (#8).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

# data dan angka model hasil ekspor notebook (#8)
APP_DATA = Path(__file__).resolve().parents[1] / "notebooks" / "output" / "app"
CFG = json.loads((APP_DATA / "model_config.json").read_text(encoding="utf-8"))
FOODS = pd.read_csv(APP_DATA / "model_data.csv")

AKG = pd.DataFrame(CFG["AKG"])
AKG_KEY = list(AKG.index)
UPPER_LIMITS = CFG["UPPER_LIMITS"]
UL_BY_COL = CFG["UL_BY_COL"]
POSITION_MIN_G = CFG["POSITION_MIN_G"]
SLOT_TEMPLATE = [(slot, tuple(roles)) for slot, roles in CFG["SLOT_TEMPLATE"]]
STEP_G = CFG["STEP_G"]
ENERGY_MAX_PCT = CFG.get("ENERGY_MAX_PCT")
NO_REPEAT_POSITIONS = tuple(CFG.get("NO_REPEAT_POSITIONS", ()))
ANIMAL_OVER_PLANT_G = CFG.get("ANIMAL_OVER_PLANT_G")
OIL = CFG["OIL"]
OIL_DAILY = OIL["gizi_per_hari"]
MAX_EVALS = CFG["MAX_EVALS"]
TUNED = CFG["TUNED"]
AGES = ["1-3", "4-6"]

# 17 pasangan (waktu makan, posisi)
POSITIONS = [(slot, pos) for slot, roles in SLOT_TEMPLATE for pos in roles]
MODEL_NUTS = AKG_KEY + [c for c in UL_BY_COL if c not in AKG_KEY]
MIN_NUTS = [c for c in AKG_KEY if c not in CFG["NOT_MIN_CONSTRAINT"]]
UL_NUTS = list(UL_BY_COL)
MAIN_MEALS = sum(1 for _, roles in SLOT_TEMPLATE if "pokok" in roles)
TOL = 1e-9
ANIMAL, PLANT = "lauk_hewani", "lauk_nabati"


def akg(age, col):
    return float(AKG.at[col, age])


def age_group(months):
    """Kelompok AKG: 12-47 bulan = 1-3 th, 48-59 bulan = 4-6 th."""
    if not 12 <= months <= 59:
        raise ValueError("umur harus 12-59 bulan")
    return "1-3" if months < 48 else "4-6"


# ==== Soal menu 1 hari (#5.2) ====
def pc1_order(X):
    """Urutkan bahan berdasarkan komponen utama pertama (PCA) dari nilai gizinya."""
    if len(X) <= 2:
        return np.arange(len(X))
    M = np.log1p(np.clip(X, 0, None))
    sd = M.std(axis=0)
    M = (M - M.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    score = M @ np.linalg.svd(M, full_matrices=False)[2][0]
    if np.corrcoef(score, M[:, 0])[0, 1] < 0:
        score = -score
    return np.argsort(score, kind="stable")


class DayProblem:
    """Soal menu 1 hari: 17 posisi, tiap posisi berisi satu bahan dan beratnya."""

    def __init__(self, age, data=None, step_g=STEP_G, search_factor=1.0, once=()):
        data = FOODS if data is None else data
        self.age, self.step, self.data = age, step_g, data.reset_index(drop=True)
        d = self.data
        # gizi dan harga per gram, gizi kosong dihitung 0
        self.A = d[MODEL_NUTS].fillna(0.0).to_numpy(float) / 100
        self.price = d["harga_per_100g_bdd"].to_numpy(float) / 100
        self.posisi = d["posisi"].to_numpy()
        col = {c: i for i, c in enumerate(MODEL_NUTS)}
        # target minimum dan batas atas setelah dikurangi minyak
        self.min_idx = np.array([col[c] for c in MIN_NUTS])
        self.T = np.array([max(akg(age, c) - OIL_DAILY.get(c, 0.0), 0.0) for c in MIN_NUTS])
        self.ul_idx = np.array([col[c] for c in UL_NUTS])
        self.U = np.array([UPPER_LIMITS[age][UL_BY_COL[c]] - OIL_DAILY.get(c, 0.0) for c in UL_NUTS])
        self.e_idx = col["energi_kkal"]
        self.E_max = (ENERGY_MAX_PCT / 100 * akg(age, "energi_kkal") - OIL_DAILY.get("energi_kkal", 0.0)
                      if ENERGY_MAX_PCT else np.inf)
        # berat minimum dan maksimum dalam kelipatan 5 g
        gmin = d["posisi"].map(POSITION_MIN_G).to_numpy(float)
        kcal_g = np.clip(d["energi_kkal"].to_numpy(float) / 100, 1e-9, None)
        gmax = np.maximum(search_factor * akg(age, "energi_kkal") / kcal_g, gmin)
        if step_g:
            self.kmin = np.ceil(gmin / step_g - 1e-9)
            self.kmax = np.maximum(np.ceil(gmax / step_g - 1e-9), self.kmin)
            gmin, gmax = self.kmin * step_g, self.kmax * step_g
        self.gmin, self.gmax = gmin, gmax
        # pilihan bahan tiap posisi, diurutkan dengan PCA
        self.cand = []
        for _, pos in POSITIONS:
            idx = np.where(self.posisi == pos)[0]
            if len(idx) == 0:
                raise ValueError(f"tidak ada bahan tersisa untuk posisi {pos}")
            self.cand.append(idx[pc1_order(d.loc[idx, AKG_KEY].fillna(0.0).to_numpy(float))])
        self.kind_name = d["jenis_hewani"].to_numpy(object)
        kinds = sorted({k for k in self.kind_name if isinstance(k, str)})
        self.kind = np.array([kinds.index(k) if isinstance(k, str) else -1 for k in self.kind_name])
        # pasangan lauk hewani di tiap makan berat
        self.animal_pairs = []
        for slot, _ in SLOT_TEMPLATE:
            qs = [q for q, (s, p) in enumerate(POSITIONS) if s == slot and p == ANIMAL]
            if qs:
                self.animal_pairs.append(tuple(qs))
        # pilihan lauk hewani kedua, tanpa jenis lauk pertama
        self.second_cand = {}
        for _, q2 in self.animal_pairs:
            self.second_cand[q2] = {k: self.cand[q2][self.kind[self.cand[q2]] != k] for k in range(len(kinds))}
        self.Q = len(POSITIONS)
        self.n_genes = 2 * self.Q
        self.n_evals = 0
        self.once_q = [q for q, (_, p) in enumerate(POSITIONS) if p in set(once) | set(NO_REPEAT_POSITIONS)]
        self.q_animal = [q for q, (_, p) in enumerate(POSITIONS) if p == ANIMAL]
        self.q_plant = [q for q, (_, p) in enumerate(POSITIONS) if p == PLANT]
        # dipakai kalau pengguna mengisi anggaran
        self.budget = None
        self.soft_akg = False
        self.akg_min = np.array([akg(age, c) for c in MIN_NUTS])
        self.oil_min = np.array([OIL_DAILY.get(c, 0.0) for c in MIN_NUTS])

    def n_choices(self):
        steps = int((self.kmax - self.kmin + 1).max()) if self.step else 0
        return max(max(len(c) for c in self.cand), steps)

    def decode(self, Z):
        Z = np.clip(Z, 0.0, 1.0).reshape(-1, self.Q, 2)
        F = np.empty(Z.shape[:2], int)
        # gen pertama: pilih bahan
        for q, foods in enumerate(self.cand):
            F[:, q] = foods[np.minimum((Z[:, q, 0] * len(foods)).astype(int), len(foods) - 1)]
        # lauk hewani kedua dipilih dari jenis lain
        for q1, q2 in self.animal_pairs:
            k1 = self.kind[F[:, q1]]
            for k, foods in self.second_cand[q2].items():
                rows = k1 == k
                if rows.any() and len(foods):
                    F[rows, q2] = foods[np.minimum((Z[rows, q2, 0] * len(foods)).astype(int), len(foods) - 1)]
        # gen kedua: pilih berat
        if self.step:
            span = self.kmax[F] - self.kmin[F] + 1
            G = self.step * (self.kmin[F] - 1 + np.clip(np.ceil(Z[..., 1] * span), 1, span))
        else:
            G = self.gmin[F] + Z[..., 1] * (self.gmax[F] - self.gmin[F])
        return F, G

    def evaluate_plan(self, F, G):
        intake = np.einsum("pq,pqn->pn", G, self.A[F])
        cost = (G * self.price[F]).sum(axis=1)
        T = self.T
        # hitung pelanggaran tiap batasan (0 = tidak melanggar)
        short = np.where(T > 0, np.maximum(0.0, T - intake[:, self.min_idx]) / np.where(T > 0, T, 1), 0.0)
        over = np.maximum(0.0, intake[:, self.ul_idx] - self.U) / self.U
        over_e = np.maximum(0.0, intake[:, self.e_idx] - self.E_max) / self.E_max
        same = sum((self.kind[F[:, q1]] == self.kind[F[:, q2]]).astype(float) for q1, q2 in self.animal_pairs)
        v = over.sum(axis=1) + over_e + same + (0.0 if self.soft_akg else short.sum(axis=1))
        if self.once_q:
            S = np.sort(F[:, self.once_q], axis=1)
            v = v + (S[:, 1:] == S[:, :-1]).sum(axis=1)
        if ANIMAL_OVER_PLANT_G is not None:
            need = G[:, self.q_plant].sum(axis=1) + ANIMAL_OVER_PLANT_G
            v = v + np.maximum(0.0, need - G[:, self.q_animal].sum(axis=1)) / need
        # biaya di atas anggaran juga dihitung sebagai pelanggaran
        if self.budget is not None:
            v = v + np.maximum(0.0, cost - self.budget) / max(self.budget, 1.0)
        # anggaran kurang: utamakan % AKG terendah, lalu total kekurangan gizi, lalu biaya
        if self.soft_akg:
            pct = np.minimum(1.0, (intake[:, self.min_idx] + self.oil_min) / self.akg_min)
            obj = 1e4 * (1.0 - pct.min(axis=1)) + (1.0 - pct).sum(axis=1) + 1e-3 * cost / max(self.budget or 1.0, 1.0)
            return dict(cost=obj, rupiah=cost, violation=v, feasible=v <= TOL, intake=intake)
        return dict(cost=cost, violation=v, feasible=v <= TOL, intake=intake)

    def evaluate(self, Z):
        self.n_evals += len(Z)
        return self.evaluate_plan(*self.decode(Z))

    def menu(self, F, G):
        d = self.data.loc[F]
        t = pd.DataFrame({"waktu_makan": [s for s, _ in POSITIONS], "posisi": [p for _, p in POSITIONS],
                          "kode": d["kode"].to_numpy(), "nama_bahan": d["nama_bahan"].to_numpy(),
                          "gram_dimakan": np.round(G, 1)})
        t["gram_beli"] = np.round(G / (d["bdd_persen"].to_numpy(float) / 100), 1)
        t["rupiah"] = (G * self.price[F]).round(0)
        return t

    def nutrients(self, F, G):
        """Asupan (bahan + minyak) dibanding AKG dan batas atas."""
        intake = self.evaluate_plan(F[None], G[None])["intake"][0]
        rows = []
        for c in AKG_KEY:
            total = intake[MODEL_NUTS.index(c)] + OIL_DAILY.get(c, 0.0)
            ul_key = UL_BY_COL.get(c)
            cap = c == "energi_kkal" and ENERGY_MAX_PCT
            rows.append({"zat_gizi": c, "total": total, "AKG": akg(self.age, c),
                         "maks": ENERGY_MAX_PCT / 100 * akg(self.age, c) if cap else np.nan,
                         "pct_AKG": 100 * total / akg(self.age, c),
                         "UL": UPPER_LIMITS[self.age][ul_key] if ul_key else np.nan})
        return pd.DataFrame(rows)

    def upper_limits(self, F, G):
        """Asupan dibanding semua batas atas, untuk ditampilkan di aplikasi."""
        intake = self.evaluate_plan(F[None], G[None])["intake"][0]
        rows = [{"zat_gizi": c, "total": intake[MODEL_NUTS.index(c)] + OIL_DAILY.get(c, 0.0),
                 "batas": UPPER_LIMITS[self.age][UL_BY_COL[c]]} for c in UL_NUTS]
        if ENERGY_MAX_PCT:
            rows.insert(0, {"zat_gizi": "energi_kkal", "total": intake[0] + OIL_DAILY.get("energi_kkal", 0.0),
                            "batas": ENERGY_MAX_PCT / 100 * akg(self.age, "energi_kkal")})
        t = pd.DataFrame(rows)
        t["pct_batas"] = 100 * t["total"] / t["batas"]
        return t


# ==== MILP (#5.3) ====
def pair_animals(parts, prob):
    parts = sorted(parts, key=lambda t: (prob.kind[t[0]], t[0]))
    M = len(parts) // 2
    return [x for m in range(M) for x in (parts[m], parts[m + M])]


def solve_milp(prob, must=(), once=(), time_limit=60.0, budget=None, prefer_new=(), differ_from=(),
               maxmin=False, akg_min=True, obj_y=None):
    """Cari menu termurah dengan MILP. Kalau semua opsi kosong, modelnya sama dengan notebook #5.3.

    must        : kode bahan yang wajib ada
    once        : posisi tambahan yang bahannya tidak boleh diulang
    budget      : batas biaya bahan (belum termasuk minyak)
    prefer_new  : kode bahan yang sudah pernah muncul, dipakai sesedikit mungkin
    differ_from : menu sebelumnya, menu baru harus punya minimal satu bahan yang berbeda
    maxmin      : dipakai kalau anggaran kurang, tujuannya menaikkan persentase AKG yang paling rendah
    akg_min     : False kalau batas minimum AKG tidak dipakai
    obj_y       : tujuan lain pengganti biaya
    """
    # variabel: u (jumlah posisi), y (berat dalam 5 g), dan untuk maxmin z dan s
    n = len(prob.data)
    unit = prob.step or 1.0
    ymin, ymax = prob.gmin / unit, prob.gmax / unit
    k = len(prob.min_idx) if maxmin else 0
    nv = 2 * n + (1 + k if maxmin else 0)
    iz = 2 * n

    def row(u=None, y=None, extra=None):
        r = np.zeros(nv)
        if u is not None:
            r[:n] = u
        if y is not None:
            r[n:2 * n] = y
        for j, v in (extra or {}).items():
            r[j] = v
        return r

    slots = {pos: sum(p == pos for _, p in POSITIONS) for pos in POSITION_MIN_G}
    m = np.array([slots[p] for p in prob.posisi], float)
    rows, lo, hi = [], [], []
    # setiap posisi harus terisi
    for pos, cnt in slots.items():
        rows.append(row(u=(prob.posisi == pos).astype(float))); lo.append(cnt); hi.append(cnt)
    # tiap jenis lauk hewani maksimal 3 kali
    for kd in np.unique(prob.kind[prob.kind >= 0]):
        rows.append(row(u=(prob.kind == kd).astype(float))); lo.append(-np.inf); hi.append(MAIN_MEALS)
    # berat di antara minimum dan maksimum
    for i in range(n):
        e = np.zeros(n); e[i] = 1.0
        rows.append(row(u=ymin[i] * e, y=-e)); lo.append(-np.inf); hi.append(0.0)
        rows.append(row(u=-ymax[i] * e, y=e)); lo.append(-np.inf); hi.append(0.0)
    A_nut = prob.A.T * unit
    # gizi minimum
    if maxmin:
        for jj, j in enumerate(prob.min_idx):
            c = MIN_NUTS[jj]
            a, oil = akg(prob.age, c), OIL_DAILY.get(c, 0.0)
            rows.append(row(y=A_nut[j], extra={iz: -a})); lo.append(-oil); hi.append(np.inf)
            rows.append(row(y=A_nut[j] / a, extra={iz + 1 + jj: 1.0})); lo.append(1 - oil / a); hi.append(np.inf)
    elif akg_min:
        for j, t in zip(prob.min_idx, prob.T):
            rows.append(row(y=A_nut[j])); lo.append(t); hi.append(np.inf)
    # batas atas gizi dan energi
    for j, ul in zip(prob.ul_idx, prob.U):
        rows.append(row(y=A_nut[j])); lo.append(-np.inf); hi.append(ul)
    if np.isfinite(prob.E_max):
        rows.append(row(y=A_nut[prob.e_idx])); lo.append(-np.inf); hi.append(prob.E_max)
    if ANIMAL_OVER_PLANT_G is not None:
        # lauk hewani >= lauk nabati
        ap = (prob.posisi == ANIMAL).astype(float) - (prob.posisi == PLANT).astype(float)
        rows.append(row(y=ap)); lo.append(ANIMAL_OVER_PLANT_G / unit); hi.append(np.inf)
    cost_c = row(y=prob.price * unit)
    if budget is not None:
        rows.append(cost_c); lo.append(-np.inf); hi.append(budget)
    codes = prob.data["kode"].to_numpy()
    # harus berbeda dari menu sebelumnya
    for S in differ_from:
        rows.append(row(u=(~np.isin(codes, list(S))).astype(float))); lo.append(1.0); hi.append(np.inf)

    integrality = np.r_[np.ones(n), np.ones(n) if prob.step else np.zeros(n), np.zeros(nv - 2 * n)]
    mu = np.where(np.isin(prob.posisi, list(set(once) | set(NO_REPEAT_POSITIONS))), np.minimum(m, 1.0), m)
    lb = np.zeros(nv)
    lb[np.where(np.isin(codes, list(must)))[0]] = 1.0
    ub = np.r_[mu, mu * ymax, np.ones(nv - 2 * n)]

    # tujuan diselesaikan berurutan, hasil tujuan sebelumnya dijadikan batasan
    stages = []
    if maxmin:
        stages += [row(extra={iz: -1.0}), row(extra={iz + 1 + jj: 1.0 for jj in range(k)})]
    if len(prefer_new):
        stages.append(row(u=np.isin(codes, list(prefer_new)).astype(float)))
    stages.append(cost_c if obj_y is None else row(y=obj_y))

    t0, r, optimal = time.perf_counter(), None, True
    for st_i, c in enumerate(stages):
        r = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integrality,
                 bounds=Bounds(lb, ub), options=dict(time_limit=time_limit, disp=False))
        if r.x is None:
            break
        optimal &= r.status == 0
        if st_i < len(stages) - 1:
            rows.append(c); lo.append(-np.inf); hi.append(float(c @ r.x) + 1e-6 * max(1.0, abs(float(c @ r.x))))
    out = dict(status=r.message, optimal=bool(optimal and r.x is not None), seconds=time.perf_counter() - t0)
    if r.x is None:
        return out | dict(feasible=False, cost=np.nan)
    # ubah hasil solver menjadi menu 17 posisi
    u, y = np.round(r.x[:n]).astype(int), r.x[n:2 * n]
    F, G = np.empty(prob.Q, int), np.empty(prob.Q)
    for pos in slots:
        qs = [q for q, (_, p) in enumerate(POSITIONS) if p == pos]
        parts = []
        for i in np.where((prob.posisi == pos) & (u > 0))[0]:
            if prob.step:
                base, extra = divmod(int(round(y[i])), u[i])
                parts += [(i, unit * (base + (1 if s < extra else 0))) for s in range(u[i])]
            else:
                parts += [(i, y[i] / u[i])] * u[i]
        if pos == ANIMAL:
            parts = pair_animals(parts, prob)
        for q, (i, g) in zip(qs, parts):
            F[q], G[q] = i, g
    ev = prob.evaluate_plan(F[None], G[None])
    out |= dict(F=F, G=G, cost=float(ev["cost"][0]), feasible=bool(ev["feasible"][0]))
    if maxmin:
        out["min_pct"] = 100 * float(r.x[iz])
    return out


# ==== PSO, GA, dan BPSO (#5.4) ====
@dataclass
class RunResult:
    cost: float
    violation: float
    feasible: bool
    F: np.ndarray
    G: np.ndarray
    n_evals: int
    seconds: float
    hist_evals: list = field(default_factory=list)
    hist_cost: list = field(default_factory=list)


def deb_order(f, v):
    infeasible = v > TOL
    return np.lexsort((np.where(infeasible, v, f), infeasible))


def deb_better(fa, va, fb, vb):
    fa_ok, fb_ok = va <= TOL, vb <= TOL
    return (fa_ok & ~fb_ok) | (fa_ok & fb_ok & (fa < fb)) | (~fa_ok & ~fb_ok & (va < vb))


class Tracker:
    def __init__(self, prob, max_evals):
        self.prob, self.max_evals = prob, max_evals
        self.Z, self.f, self.v = None, np.inf, np.inf
        self.hist_evals, self.hist_cost = [], []

    def update(self, Z, ev):
        i = deb_order(ev["cost"], ev["violation"])[0]
        if self.Z is None or deb_better(ev["cost"][i], ev["violation"][i], self.f, self.v):
            self.Z, self.f, self.v = Z[i].copy(), ev["cost"][i], ev["violation"][i]
        self.hist_evals.append(self.prob.n_evals)
        self.hist_cost.append(self.f if self.v <= TOL else np.nan)

    def done(self):
        return self.prob.n_evals >= self.max_evals

    def result(self, t0):
        F, G = self.prob.decode(self.Z[None])
        return RunResult(float(self.f), float(self.v), bool(self.v <= TOL), F[0], G[0], self.prob.n_evals,
                         time.perf_counter() - t0, self.hist_evals, self.hist_cost)


def run_pso(prob, seed, max_evals, pop, w_max, w_min, c1, c2, vmax_frac):
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    prob.n_evals, tr = 0, Tracker(prob, max_evals)
    iters = max(1, int(np.ceil((max_evals - pop) / pop)))
    Z = rng.uniform(size=(pop, prob.n_genes)); V = rng.uniform(-vmax_frac, vmax_frac, size=Z.shape)
    ev = prob.evaluate(Z); tr.update(Z, ev)
    pZ, pf, pv = Z.copy(), ev["cost"].copy(), ev["violation"].copy()
    for t in range(iters):
        if tr.done():
            break
        # bobot inersia turun dari w_max ke w_min
        w = w_max - (w_max - w_min) * t / max(1, iters - 1)
        r1, r2 = rng.uniform(size=Z.shape), rng.uniform(size=Z.shape)
        V = np.clip(w * V + c1 * r1 * (pZ - Z) + c2 * r2 * (tr.Z[None, :] - Z), -vmax_frac, vmax_frac)
        Z = np.clip(Z + V, 0.0, 1.0)
        ev = prob.evaluate(Z)
        better = deb_better(ev["cost"], ev["violation"], pf, pv)
        pZ[better], pf[better], pv[better] = Z[better], ev["cost"][better], ev["violation"][better]
        tr.update(Z, ev)
    return tr.result(t0)


# pilih induk dengan seleksi turnamen
def tournament(f, v, rng, n, k):
    rank = np.empty(len(f), int)
    rank[deb_order(f, v)] = np.arange(len(f))
    cand = rng.integers(0, len(f), size=(n, k))
    return cand[np.arange(n), np.argmin(rank[cand], axis=1)]


def crossover(P1, P2, pc, rng, kind):
    n_pairs, n = P1.shape
    if kind == "uniform":
        child = np.where(rng.uniform(size=(n_pairs, n)) < 0.5, P2, P1)
    else:
        child = np.where(np.arange(n)[None, :] >= rng.integers(1, n, size=(n_pairs, 1)), P2, P1)
    return np.where(rng.uniform(size=(n_pairs, 1)) < pc, child, P1)


# mutasi: tambah angka acak normal pada sebagian gen
def mutate(Z, pm, sigma, rng):
    hit = rng.uniform(size=Z.shape) < pm
    return np.clip(np.where(hit, Z + rng.normal(0.0, sigma, size=Z.shape), Z), 0.0, 1.0)


def run_ga(prob, seed, max_evals, pop, pc, pm_genes, sigma, tournament_k, elitism, crossover_kind):
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    prob.n_evals, tr = 0, Tracker(prob, max_evals)
    Z = rng.uniform(size=(pop, prob.n_genes))
    ev = prob.evaluate(Z); tr.update(Z, ev)
    while not tr.done():
        par = tournament(ev["cost"], ev["violation"], rng, pop, tournament_k)
        children = mutate(crossover(Z[par], Z[np.roll(par, -1)], pc, rng, crossover_kind),
                          pm_genes / prob.n_genes, sigma, rng)
        # elitisme: menu terbaik dibawa ke generasi berikutnya
        elite = deb_order(ev["cost"], ev["violation"])[:elitism]
        children[rng.choice(pop, size=len(elite), replace=False)] = Z[elite]
        Z = children
        ev = prob.evaluate(Z); tr.update(Z, ev)
    return tr.result(t0)


# jumlah bit per gen, sama dengan notebook #5.4
BITS = 12
BIT_W = 2.0 ** np.arange(BITS - 1, -1, -1)


def bits_to_genes(X, n_genes):
    ints = X.reshape(len(X), n_genes, BITS) @ BIT_W
    return (ints + 0.5) / 2 ** BITS


def run_bpso(prob, seed, max_evals, pop, c1, c2, vmax):
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    prob.n_evals, tr = 0, Tracker(prob, max_evals)
    nb = prob.n_genes * BITS
    X = (rng.uniform(size=(pop, nb)) < 0.5).astype(float)
    V = rng.uniform(-vmax, vmax, size=X.shape)
    Z = bits_to_genes(X, prob.n_genes)
    ev = prob.evaluate(Z); tr.update(Z, ev)
    pX, pf, pv = X.copy(), ev["cost"].copy(), ev["violation"].copy()
    while not tr.done():
        g = deb_order(pf, pv)[0]
        r1, r2 = rng.uniform(size=X.shape), rng.uniform(size=X.shape)
        V = np.clip(V + c1 * r1 * (pX - X) + c2 * r2 * (pX[g][None, :] - X), -vmax, vmax)
        # bit bernilai 1 dengan peluang sigmoid(V)
        X = (rng.uniform(size=X.shape) < 1.0 / (1.0 + np.exp(-V))).astype(float)
        Z = bits_to_genes(X, prob.n_genes)
        ev = prob.evaluate(Z)
        better = deb_better(ev["cost"], ev["violation"], pf, pv)
        pX[better], pf[better], pv[better] = X[better], ev["cost"][better], ev["violation"][better]
        tr.update(Z, ev)
    return tr.result(t0)


RUNNERS = {"pso": run_pso, "ga": run_ga, "bpso": run_bpso}


# ==== Fungsi untuk aplikasi ====
# berat telur tanpa cangkang per butir (g), hasil penimbangan
EGG_EDIBLE_G_PER_PIECE = {"HR011": 8.92, "HR002": 54.7, "HR001": 35.3, "HR008": 60.7}
PART_LABEL = {"pokok": "Makanan pokok", "lauk_hewani": "Lauk hewani", "lauk_nabati": "Lauk nabati",
              "sayur": "Sayur", "buah": "Buah"}


# bagian menu yang sebaiknya berbeda antar menu alternatif
DIFFER_DEFAULT = ("lauk_hewani", "lauk_nabati", "sayur", "buah")


def _rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def solve_day(age, algo="milp", avoid=(), must=(), seed=0, max_evals=MAX_EVALS, once=(), budget=None,
              prefer_new=(), differ_from=()):
    """Buat satu menu untuk 1 hari. budget sudah termasuk minyak goreng.

    Kalau anggaran cukup, hasilnya menu termurah yang memenuhi AKG. Kalau kurang, hasilnya menu dengan pemenuhan gizi
    terbaik dalam anggaran (short=True).
    """
    data = FOODS[~FOODS["kode"].isin(list(avoid)) | FOODS["kode"].isin(list(must))]
    try:
        prob = DayProblem(age, data=data, once=once)
    except ValueError as e:
        return dict(ok=False, message=str(e))
    oil = OIL["rupiah_per_hari"]
    food_budget = budget - oil if budget else None
    # menu termurah yang memenuhi AKG, tanpa melihat anggaran
    base = solve_milp(prob, must=must, once=once)
    if not base.get("feasible"):
        return dict(ok=False, proven=True, message=explain_infeasible(prob, must=must, once=once))
    info = dict(prob=prob, min_cost=base["cost"] + oil, short=False, min_pct=100.0)

    # anggaran kurang
    if food_budget is not None and base["cost"] > food_budget + 1e-6:
        r = solve_milp(prob, must=must, once=once, budget=food_budget, prefer_new=prefer_new,
                       differ_from=differ_from, maxmin=True)
        # porsi minimum saja tidak muat dalam anggaran
        if r.get("F") is None:
            floor = solve_milp(prob, must=must, once=once, akg_min=False)
            need = floor["cost"] + oil if floor.get("F") is not None else np.nan
            msg = (f"Anggaran {_rp(budget)} tidak cukup untuk menyusun menu dengan porsi minimum (paling murah "
                   f"{_rp(need)}, itu pun belum memenuhi AKG). Menu yang memenuhi AKG mulai "
                   f"{_rp(info['min_cost'])} per hari." if not differ_from else
                   f"Tidak ada menu lain dalam anggaran {_rp(budget)}.")
            return dict(ok=False, message=msg, min_cost=info["min_cost"])
        milp_short = info | dict(ok=True, F=r["F"], G=r["G"], cost=r["cost"], optimal=r["optimal"],
                                 seconds=r["seconds"], short=True, min_pct=r["min_pct"])
        if algo == "milp":
            return milp_short
        # metaheuristik dengan anggaran kurang
        prob.budget, prob.soft_akg = food_budget, True
        m = RUNNERS[algo](prob, seed=seed, max_evals=max_evals, **TUNED[algo])
        prob.soft_akg = False
        if not m.feasible:
            evals = f"{m.n_evals:,}".replace(",", ".")
            note = (f"{algo.upper()} tidak menemukan menu dalam anggaran yang memenuhi semua batasan "
                    f"dalam {evals} evaluasi. Ini sifat algoritma acak, bukan karena pilihan Anda. "
                    "Yang ditampilkan adalah hasil MILP.")
            return milp_short | dict(fallback=algo, fallback_note=note, seconds=r["seconds"] + m.seconds)
        cost = float((m.G * prob.price[m.F]).sum())
        low = prob.nutrients(m.F, m.G).set_index("zat_gizi").loc[MIN_NUTS, "pct_AKG"].min()
        return info | dict(ok=True, F=m.F, G=m.G, cost=cost, optimal=False, seconds=r["seconds"] + m.seconds,
                           short=True, min_pct=float(min(low, 100.0)))

    # anggaran cukup
    def zone2_milp():
        r = base
        if food_budget is not None or len(prefer_new) or len(differ_from):
            r = solve_milp(prob, must=must, once=once, budget=food_budget, prefer_new=prefer_new,
                           differ_from=differ_from)
        if not r.get("feasible"):
            msg = (f"Tidak ada menu lain yang memenuhi AKG dalam anggaran {_rp(budget)}." if budget else
                   "Tidak ada menu lain yang memenuhi AKG dengan pilihan bahan ini.")
            return dict(ok=False, proven=True, message=msg, min_cost=info["min_cost"])
        return info | dict(ok=True, F=r["F"], G=r["G"], cost=r["cost"], optimal=r["optimal"], seconds=r["seconds"])

    if algo == "milp":
        return zone2_milp()

    prob.budget = food_budget
    r = RUNNERS[algo](prob, seed=seed, max_evals=max_evals, **TUNED[algo])
    if r.feasible:
        return info | dict(ok=True, F=r.F, G=r.G, cost=r.cost, optimal=False, seconds=r.seconds)
    prob.budget = None
    # metaheuristik gagal, jadi pakai menu dari MILP
    fb = zone2_milp()
    evals = f"{r.n_evals:,}".replace(",", ".")
    note = (f"{algo.upper()} tidak menemukan menu yang memenuhi semua batasan dalam {evals} evaluasi. "
            "Ini sifat algoritma acak (tidak menjamin menemukan menu), bukan karena pilihan Anda: "
            "menu yang memenuhi semua batasan memang ada.")
    if not fb["ok"]:
        return fb
    return fb | dict(fallback=algo, fallback_note=note + " Yang ditampilkan adalah hasil MILP.",
                     seconds=fb["seconds"] + r.seconds)


NUT_NAME = {"energi_kkal": "energi", "protein_g": "protein", "lemak_g": "lemak", "karbohidrat_g": "karbohidrat",
            "serat_g": "serat", "kalsium_mg": "kalsium", "fosfor_mg": "fosfor", "besi_mg": "besi",
            "natrium_mg": "natrium", "kalium_mg": "kalium", "tembaga_mg": "tembaga", "seng_mg": "seng",
            "vitamin_a_re": "vitamin A", "thiamin_mg": "thiamin", "riboflavin_mg": "riboflavin",
            "niasin_mg": "niasin", "vitamin_c_mg": "vitamin C"}


def explain_infeasible(prob, must=(), once=()):
    """Jelaskan kenapa tidak ada menu yang memenuhi semua batasan.

    Tiap zat gizi dimaksimalkan satu per satu. Kalau maksimumnya masih di bawah 100 % AKG, zat gizi itu memang tidak bisa
    dipenuhi dari bahan yang tersisa.
    """
    if solve_milp(prob, must=must, once=once, akg_min=False).get("F") is None:
        return ("Tidak ada menu yang mungkin dengan pilihan bahan ini (dibuktikan MILP): bahan yang tersisa tidak "
                "cukup untuk mengisi pola menu (3 makan utama + 2 buah, lauk/sayur/buah tidak berulang) tanpa "
                "melewati batas atas (UL) atau batas energi. "
                + ("Coba kurangi daftar Wajib ada atau daftar Hindari." if len(must) else
                   "Coba kurangi daftar Hindari."))
    unit = prob.step or 1.0
    low = []
    for jj, j in enumerate(prob.min_idx):
        a_j = prob.A[:, j] * unit
        r = solve_milp(prob, must=must, once=once, akg_min=False, obj_y=-a_j)
        c = MIN_NUTS[jj]
        intake = prob.nutrients(r["F"], r["G"]).set_index("zat_gizi").at[c, "pct_AKG"]
        if intake < 99.95:
            low.append((intake, c))
    head = "Tidak ada menu yang memenuhi semua batasan gizi dengan pilihan bahan ini (dibuktikan MILP). "
    if low:
        names = ", ".join(f"{NUT_NAME.get(c, c)} (paling tinggi {p:.0f} % AKG)" for p, c in sorted(low))
        return (head + f"Bahan yang tersisa tidak bisa mencukupi: {names}. "
                "Coba keluarkan bahan sumber zat gizi tersebut dari daftar Hindari.")
    return (head + "Tiap zat gizi bisa dicukupi sendiri-sendiri, tetapi tidak sekaligus dalam satu menu "
            "(batas atas atau batas energi ikut membatasi). Coba kurangi daftar Hindari"
            + (" atau Wajib ada." if len(must) else "."))


def _codes(r, parts=None):
    used = r["prob"].data.loc[r["F"]]
    return set(used["kode"] if parts is None else used.loc[used["posisi"].isin(parts), "kode"])


# jumlah menu maksimal bawaan aplikasi
MAX_MENUS = 10


def alternatives(age, n=MAX_MENUS, differ=DIFFER_DEFAULT, algo="milp", avoid=(), must=(), seed=0, once=(),
                 budget=None):
    """Buat sampai n menu berbeda yang masih dalam anggaran.

    Berhenti kalau menu berikutnya tidak bisa dibuat atau tidak membawa bahan baru.
    """
    out, shown, menus, banned = [], set(), [], set(avoid)
    for k in range(n):
        r = solve_day(age, algo, avoid=banned, must=must, seed=seed + k, once=once, budget=budget,
                      prefer_new=shown - set(must), differ_from=menus)
        if not r["ok"]:
            r["message"] = f"Menu {k + 1}: {r['message']}"
            out.append(r)
            break
        if k and not (_codes(r, differ or None) - shown - set(must)):
            where = f"dalam anggaran {_rp(budget)}" if budget else "dengan pilihan bahan ini"
            out.append(dict(ok=False, no_new=True, min_cost=r.get("min_cost"),
                            message=f"Tidak ada menu lain {where} yang membawa bahan baru."))
            break
        out.append(r)
        shown |= _codes(r, differ or None)
        menus.append(_codes(r))
        # untuk metaheuristik, bahan yang sudah muncul dilarang di menu berikutnya
        if algo != "milp":
            banned |= _codes(r, differ or None) - set(must)
    return out


def variety(menus, parts=DIFFER_DEFAULT):
    """Jumlah bahan berbeda dan lauk hewani berbeda dari semua menu."""
    return dict(bahan=len(set().union(set(), *[_codes(r, parts) for r in menus])),
                hewani=len(set().union(set(), *[_codes(r, ("lauk_hewani",)) for r in menus])))


# perkiraan jumlah butir telur
def pieces(kode, gram_dimakan):
    w = EGG_EDIBLE_G_PER_PIECE.get(kode)
    return round(gram_dimakan / w, 1) if w else None


# daftar belanja per bahan, diurutkan dari yang termahal
def shopping_list(menu):
    s = (menu.groupby(["kode", "nama_bahan"], as_index=False)
         .agg(gram_dimakan=("gram_dimakan", "sum"), gram_beli=("gram_beli", "sum"), rupiah=("rupiah", "sum")))
    return s.sort_values("rupiah", ascending=False).reset_index(drop=True)
