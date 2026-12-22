"""
StunCare app -- the menu model of the thesis notebook, for the app.

Source of truth = notebooks/stuncare_skripsi.ipynb. The notebook (#9) saves the model data and every number of the
model to notebooks/output/app/ (model_data.csv, model_config.json); this module reads them. The classes and functions
below are copied from the notebook cells #5.2 (DayProblem), #5.3 (solve_milp) and #5.4 (PSO, GA, BPSO) with two
additions for the app:
  * solve_milp(..., must=...) : foods the user wants in the menu (u_i >= 1);
  * DayProblem(data=...)      : the caller may pass the data without the foods the user avoids;
  * budget                    : solve_milp(budget=...) adds cost <= budget; when the budget is below the cheapest
                                menu that meets AKG, solve_milp(maxmin=True) gives the best menu within the budget
                                (highest lowest-% AKG); prefer_new / differ_from give other menus within the budget.
With every app option off, the model is exactly the notebook model.
tests/test_model.py checks that the MILP optimum is the same as in the notebook.
"""
# File layout:
#   1. load the exported model (data + config) and derive the constants
#   2. #5.2 DayProblem  : one day's menu problem (decode genes -> menu, evaluate cost + violation)
#   3. #5.3 solve_milp  : exact optimum (MILP)
#   4. #5.4 PSO, GA, BPSO
#   5. app layer        : one menu, alternative menus, 7-day plan, egg pieces, shopping list
# Detailed line-by-line explanations of sections 2-4 are in the notebook cells with the same numbers.

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

# ---------------------------------------------------------------- 1. exported model (notebook #9)
APP_DATA = Path(__file__).resolve().parents[1] / "notebooks" / "output" / "app"   # notebooks/output/app
CFG = json.loads((APP_DATA / "model_config.json").read_text(encoding="utf-8"))   # every number of the model
FOODS = pd.read_csv(APP_DATA / "model_data.csv")    # the 227 foods (notebook `final`)

AKG = pd.DataFrame(CFG["AKG"])                      # rows = nutrient, columns = "1-3", "4-6"
AKG_KEY = list(AKG.index)                           # the 17 AKG nutrients
UPPER_LIMITS = CFG["UPPER_LIMITS"]                  # age -> UL key -> limit
UL_BY_COL = CFG["UL_BY_COL"]                        # data column -> UL key
POSITION_MIN_G = CFG["POSITION_MIN_G"]              # minimum grams per position
SLOT_TEMPLATE = [(slot, tuple(roles)) for slot, roles in CFG["SLOT_TEMPLATE"]]   # 3 meals + 2 fruit snacks
STEP_G = CFG["STEP_G"]                              # grams in multiples of 5
ENERGY_MAX_PCT = CFG.get("ENERGY_MAX_PCT")          # None = no energy cap (older export)
NO_REPEAT_POSITIONS = tuple(CFG.get("NO_REPEAT_POSITIONS", ()))   # experiment variety rule (#1.3); () = older export
ANIMAL_OVER_PLANT_G = CFG.get("ANIMAL_OVER_PLANT_G")   # animal g >= plant g + this (#1.3); None = old export
OIL = CFG["OIL"]                                    # oil: grams, Rp and nutrients per day
OIL_DAILY = OIL["gizi_per_hari"]
MAX_EVALS = CFG["MAX_EVALS"]                        # evaluation budget per metaheuristic run (200,000)
TUNED = CFG["TUNED"]                                # tuned parameters per algorithm (#5.5)
AGES = ["1-3", "4-6"]

POSITIONS = [(slot, pos) for slot, roles in SLOT_TEMPLATE for pos in roles]   # the 17 (meal, position) pairs
MODEL_NUTS = AKG_KEY + [c for c in UL_BY_COL if c not in AKG_KEY]   # AKG nutrients + retinol (UL only)
MIN_NUTS = [c for c in AKG_KEY if c not in CFG["NOT_MIN_CONSTRAINT"]]   # nutrients with a minimum (not sodium)
UL_NUTS = list(UL_BY_COL)                           # nutrients with an upper limit
MAIN_MEALS = sum(1 for _, roles in SLOT_TEMPLATE if "pokok" in roles)   # 3
TOL = 1e-9                                          # violation <= TOL counts as feasible
ANIMAL, PLANT = "lauk_hewani", "lauk_nabati"


def akg(age, col):
    return float(AKG.at[col, age])                  # AKG of one nutrient for one age group


def age_group(months):
    """AKG Permenkes 28/2019: 12-47 months -> 1-3 th, 48-59 months -> 4-6 th (notebook #1.3)."""
    if not 12 <= months <= 59:
        raise ValueError("umur harus 12-59 bulan")
    return "1-3" if months < 48 else "4-6"


# ---------------------------------------------------------------- #5.2 problem
def pc1_order(X):
    """Indices of rows of X sorted by the first principal component (log, standardised); sign: + with energy."""
    # foods with similar nutrients end up next to each other on the food gene
    if len(X) <= 2:
        return np.arange(len(X))
    M = np.log1p(np.clip(X, 0, None))               # log scale
    sd = M.std(axis=0)
    M = (M - M.mean(axis=0)) / np.where(sd > 0, sd, 1.0)   # standardise
    score = M @ np.linalg.svd(M, full_matrices=False)[2][0]   # 1st principal component
    if np.corrcoef(score, M[:, 0])[0, 1] < 0:       # column 0 = energy: higher score = more energy
        score = -score
    return np.argsort(score, kind="stable")


class DayProblem:
    """One-day menu: 17 positions, one food + grams per position; minimum cost s.t. nutrient targets and UL."""

    def __init__(self, age, data=None, step_g=STEP_G, search_factor=1.0, once=()):
        data = FOODS if data is None else data      # app: data without the avoided foods
        self.age, self.step, self.data = age, step_g, data.reset_index(drop=True)
        d = self.data
        self.A = d[MODEL_NUTS].fillna(0.0).to_numpy(float) / 100   # nutrient per gram (empty = 0)
        self.price = d["harga_per_100g_bdd"].to_numpy(float) / 100   # Rp per gram eaten
        self.posisi = d["posisi"].to_numpy()
        col = {c: i for i, c in enumerate(MODEL_NUTS)}
        self.min_idx = np.array([col[c] for c in MIN_NUTS])
        self.T = np.array([max(akg(age, c) - OIL_DAILY.get(c, 0.0), 0.0) for c in MIN_NUTS])   # target = AKG - oil
        self.ul_idx = np.array([col[c] for c in UL_NUTS])
        self.U = np.array([UPPER_LIMITS[age][UL_BY_COL[c]] - OIL_DAILY.get(c, 0.0) for c in UL_NUTS])   # UL - oil
        self.e_idx = col["energi_kkal"]
        # energy cap for the foods (130 % AKG - oil); inf if the export has no cap
        self.E_max = (ENERGY_MAX_PCT / 100 * akg(age, "energi_kkal") - OIL_DAILY.get("energi_kkal", 0.0)
                      if ENERGY_MAX_PCT else np.inf)
        gmin = d["posisi"].map(POSITION_MIN_G).to_numpy(float)   # minimum grams per food
        kcal_g = np.clip(d["energi_kkal"].to_numpy(float) / 100, 1e-9, None)
        gmax = np.maximum(search_factor * akg(age, "energi_kkal") / kcal_g, gmin)   # grams giving 100 % energy alone
        if step_g:                                  # grams on the 5-g grid
            self.kmin = np.ceil(gmin / step_g - 1e-9)
            self.kmax = np.maximum(np.ceil(gmax / step_g - 1e-9), self.kmin)
            gmin, gmax = self.kmin * step_g, self.kmax * step_g
        self.gmin, self.gmax = gmin, gmax
        self.cand = []                              # candidate foods per position, sorted by PC1
        for _, pos in POSITIONS:
            idx = np.where(self.posisi == pos)[0]
            if len(idx) == 0:                       # app: the user avoided every food of a position
                raise ValueError(f"tidak ada bahan tersisa untuk posisi {pos}")
            self.cand.append(idx[pc1_order(d.loc[idx, AKG_KEY].fillna(0.0).to_numpy(float))])
        self.kind_name = d["jenis_hewani"].to_numpy(object)   # telur / ikan / unggas / daging
        kinds = sorted({k for k in self.kind_name if isinstance(k, str)})
        self.kind = np.array([kinds.index(k) if isinstance(k, str) else -1 for k in self.kind_name])
        self.animal_pairs = []                      # the two animal positions of each main meal
        for slot, _ in SLOT_TEMPLATE:
            qs = [q for q, (s, p) in enumerate(POSITIONS) if s == slot and p == ANIMAL]
            if qs:
                self.animal_pairs.append(tuple(qs))
        self.second_cand = {}                       # 2nd animal dish: candidates without the 1st dish's kind
        for _, q2 in self.animal_pairs:
            self.second_cand[q2] = {k: self.cand[q2][self.kind[self.cand[q2]] != k] for k in range(len(kinds))}
        self.Q = len(POSITIONS)                     # 17
        self.n_genes = 2 * self.Q                   # 34
        self.n_evals = 0
        # no repeat within the day: experiment rule (NO_REPEAT_POSITIONS) + app option (once, e.g. pokok)
        self.once_q = [q for q, (_, p) in enumerate(POSITIONS) if p in set(once) | set(NO_REPEAT_POSITIONS)]
        self.q_animal = [q for q, (_, p) in enumerate(POSITIONS) if p == ANIMAL]
        self.q_plant = [q for q, (_, p) in enumerate(POSITIONS) if p == PLANT]
        self.budget = None                          # app: Rp for the foods; None = no budget (notebook model)
        # app, budget below the cheapest AKG menu: AKG minimums become the objective, not constraints
        self.soft_akg = False
        self.akg_min = np.array([akg(age, c) for c in MIN_NUTS])            # AKG of the nutrients with a minimum
        self.oil_min = np.array([OIL_DAILY.get(c, 0.0) for c in MIN_NUTS])  # their share from cooking oil

    def n_choices(self):
        # largest number of options of one gene (foods of a position, or 5-g steps)
        steps = int((self.kmax - self.kmin + 1).max()) if self.step else 0
        return max(max(len(c) for c in self.cand), steps)

    def decode(self, Z):
        # genes Z (P, 34) in [0, 1] -> foods F (P, 17) and grams G (P, 17)
        Z = np.clip(Z, 0.0, 1.0).reshape(-1, self.Q, 2)
        F = np.empty(Z.shape[:2], int)
        for q, foods in enumerate(self.cand):       # food gene -> index into the candidate list
            F[:, q] = foods[np.minimum((Z[:, q, 0] * len(foods)).astype(int), len(foods) - 1)]
        for q1, q2 in self.animal_pairs:            # 2nd animal dish re-picked from the other kinds
            k1 = self.kind[F[:, q1]]
            for k, foods in self.second_cand[q2].items():
                rows = k1 == k
                if rows.any() and len(foods):
                    F[rows, q2] = foods[np.minimum((Z[rows, q2, 0] * len(foods)).astype(int), len(foods) - 1)]
        if self.step:                               # gram gene -> one of the 5-g steps between min and max
            span = self.kmax[F] - self.kmin[F] + 1
            G = self.step * (self.kmin[F] - 1 + np.clip(np.ceil(Z[..., 1] * span), 1, span))
        else:                                       # continuous grams (not used by the app)
            G = self.gmin[F] + Z[..., 1] * (self.gmax[F] - self.gmin[F])
        return F, G

    def evaluate_plan(self, F, G):
        # cost (Rp) and violation (sum of relative breaches; 0 = feasible) of every menu
        intake = np.einsum("pq,pqn->pn", G, self.A[F])   # nutrient totals per menu
        cost = (G * self.price[F]).sum(axis=1)
        T = self.T
        short = np.where(T > 0, np.maximum(0.0, T - intake[:, self.min_idx]) / np.where(T > 0, T, 1), 0.0)   # below AKG
        over = np.maximum(0.0, intake[:, self.ul_idx] - self.U) / self.U    # above UL
        over_e = np.maximum(0.0, intake[:, self.e_idx] - self.E_max) / self.E_max   # above the energy cap
        same = sum((self.kind[F[:, q1]] == self.kind[F[:, q2]]).astype(float) for q1, q2 in self.animal_pairs)
        v = over.sum(axis=1) + over_e + same + (0.0 if self.soft_akg else short.sum(axis=1))
        if self.once_q:                                                      # repeated foods count as violation
            S = np.sort(F[:, self.once_q], axis=1)
            v = v + (S[:, 1:] == S[:, :-1]).sum(axis=1)
        if ANIMAL_OVER_PLANT_G is not None:                  # animal grams >= plant grams (+ margin, 0 g)
            need = G[:, self.q_plant].sum(axis=1) + ANIMAL_OVER_PLANT_G
            v = v + np.maximum(0.0, need - G[:, self.q_animal].sum(axis=1)) / need
        if self.budget is not None:                 # app: cost above the budget counts as violation
            v = v + np.maximum(0.0, cost - self.budget) / max(self.budget, 1.0)
        if self.soft_akg:                           # objective = AKG shortfall, same order as MILP maxmin:
            # 1) lowest % AKG as high as possible, 2) total shortfall, 3) cost (weights make the order lexicographic
            # in practice: 0.1 %-point of the lowest nutrient outweighs the whole total shortfall of 16 nutrients)
            pct = np.minimum(1.0, (intake[:, self.min_idx] + self.oil_min) / self.akg_min)
            obj = 1e4 * (1.0 - pct.min(axis=1)) + (1.0 - pct).sum(axis=1) + 1e-3 * cost / max(self.budget or 1.0, 1.0)
            return dict(cost=obj, rupiah=cost, violation=v, feasible=v <= TOL, intake=intake)
        return dict(cost=cost, violation=v, feasible=v <= TOL, intake=intake)

    def evaluate(self, Z):
        self.n_evals += len(Z)                      # count evaluated menus (the budget)
        return self.evaluate_plan(*self.decode(Z))

    def menu(self, F, G):
        # table of one menu: meal, position, food, grams eaten / to buy, Rp
        d = self.data.loc[F]
        t = pd.DataFrame({"waktu_makan": [s for s, _ in POSITIONS], "posisi": [p for _, p in POSITIONS],
                          "kode": d["kode"].to_numpy(), "nama_bahan": d["nama_bahan"].to_numpy(),
                          "gram_dimakan": np.round(G, 1)})
        t["gram_beli"] = np.round(G / (d["bdd_persen"].to_numpy(float) / 100), 1)   # eaten / BDD
        t["rupiah"] = (G * self.price[F]).round(0)
        return t

    def nutrients(self, F, G):
        """Intake (food + oil) vs AKG and UL, per nutrient (notebook #5.3 nutrient_table)."""
        intake = self.evaluate_plan(F[None], G[None])["intake"][0]
        rows = []
        for c in AKG_KEY:
            total = intake[MODEL_NUTS.index(c)] + OIL_DAILY.get(c, 0.0)   # foods + oil
            ul_key = UL_BY_COL.get(c)
            cap = c == "energi_kkal" and ENERGY_MAX_PCT                   # energy has an upper cap
            rows.append({"zat_gizi": c, "total": total, "AKG": akg(self.age, c),
                         "maks": ENERGY_MAX_PCT / 100 * akg(self.age, c) if cap else np.nan,
                         "pct_AKG": 100 * total / akg(self.age, c),
                         "UL": UPPER_LIMITS[self.age][ul_key] if ul_key else np.nan})
        return pd.DataFrame(rows)

    def upper_limits(self, F, G):
        """Intake (food + oil) vs every upper limit used by the model: UL per nutrient (vitamin A as retinol,
        sodium as CDRR) and the energy cap. Same limits as the constraints, only for display."""
        intake = self.evaluate_plan(F[None], G[None])["intake"][0]
        rows = [{"zat_gizi": c, "total": intake[MODEL_NUTS.index(c)] + OIL_DAILY.get(c, 0.0),
                 "batas": UPPER_LIMITS[self.age][UL_BY_COL[c]]} for c in UL_NUTS]
        if ENERGY_MAX_PCT:
            rows.insert(0, {"zat_gizi": "energi_kkal", "total": intake[0] + OIL_DAILY.get("energi_kkal", 0.0),
                            "batas": ENERGY_MAX_PCT / 100 * akg(self.age, "energi_kkal")})
        t = pd.DataFrame(rows)
        t["pct_batas"] = 100 * t["total"] / t["batas"]
        return t


# ---------------------------------------------------------------- #5.3 MILP
def pair_animals(parts, prob):
    # order the 6 animal parts so each meal gets two different kinds (notebook #5.3)
    parts = sorted(parts, key=lambda t: (prob.kind[t[0]], t[0]))
    M = len(parts) // 2
    return [x for m in range(M) for x in (parts[m], parts[m + M])]


def solve_milp(prob, must=(), once=(), time_limit=60.0, budget=None, prefer_new=(), differ_from=(),
               maxmin=False, akg_min=True, obj_y=None):
    """Cheapest menu (proven optimal when status is optimal). must = codes that have to be in the menu;
    once = extra parts (posisi) whose foods may be used at most once per day (app option, e.g. pokok);
    the experiment rule NO_REPEAT_POSITIONS always applies.
    App options (all off = the notebook model #5.3):
      budget      : Rp for the foods (oil excluded); adds cost <= budget.
      prefer_new  : codes already shown; first use as few of them as possible (count of positions), then cost.
      differ_from : code sets of earlier menus; the menu must use at least one food outside each set.
      maxmin      : for a budget below the cheapest AKG menu. The AKG minimums are replaced by:
                    1) maximise z = the lowest % AKG over the nutrients (z <= 100 %),
                    2) then minimise the total shortfall below 100 % AKG, 3) then prefer_new, 4) then cost.
                    UL, energy cap, menu pattern and animal >= plant stay hard constraints.
      akg_min     : False drops the AKG minimums (cheapest menu of minimum portions; used for messages).
      obj_y       : coefficients per 5-g step of each food; minimised instead of cost (explain_infeasible).
    The objectives are solved one after another (lexicographic): each optimum is kept as a constraint."""
    # variables: u_i (positions food i fills), y_i (total 5-g steps of food i), then for maxmin z and s_j
    n = len(prob.data)
    unit = prob.step or 1.0
    ymin, ymax = prob.gmin / unit, prob.gmax / unit
    k = len(prob.min_idx) if maxmin else 0          # shortfall variables s_j (one per AKG nutrient)
    nv = 2 * n + (1 + k if maxmin else 0)           # number of variables
    iz = 2 * n                                      # index of z

    def row(u=None, y=None, extra=None):            # one constraint row over all variables
        r = np.zeros(nv)
        if u is not None:
            r[:n] = u
        if y is not None:
            r[n:2 * n] = y
        for j, v in (extra or {}).items():
            r[j] = v
        return r

    slots = {pos: sum(p == pos for _, p in POSITIONS) for pos in POSITION_MIN_G}   # positions per kind
    m = np.array([slots[p] for p in prob.posisi], float)
    rows, lo, hi = [], [], []
    for pos, cnt in slots.items():                  # fill every position
        rows.append(row(u=(prob.posisi == pos).astype(float))); lo.append(cnt); hi.append(cnt)
    for kd in np.unique(prob.kind[prob.kind >= 0]):  # each animal kind at most once per main meal
        rows.append(row(u=(prob.kind == kd).astype(float))); lo.append(-np.inf); hi.append(MAIN_MEALS)
    for i in range(n):                              # ymin*u <= y <= ymax*u
        e = np.zeros(n); e[i] = 1.0
        rows.append(row(u=ymin[i] * e, y=-e)); lo.append(-np.inf); hi.append(0.0)
        rows.append(row(u=-ymax[i] * e, y=e)); lo.append(-np.inf); hi.append(0.0)
    A_nut = prob.A.T * unit
    if maxmin:                                      # % AKG of each nutrient (foods + oil) >= z, and shortfall s_j
        for jj, j in enumerate(prob.min_idx):
            c = MIN_NUTS[jj]
            a, oil = akg(prob.age, c), OIL_DAILY.get(c, 0.0)
            rows.append(row(y=A_nut[j], extra={iz: -a})); lo.append(-oil); hi.append(np.inf)   # A y + oil >= a z
            rows.append(row(y=A_nut[j] / a, extra={iz + 1 + jj: 1.0})); lo.append(1 - oil / a); hi.append(np.inf)
    elif akg_min:
        for j, t in zip(prob.min_idx, prob.T):      # AKG minimums
            rows.append(row(y=A_nut[j])); lo.append(t); hi.append(np.inf)
    for j, ul in zip(prob.ul_idx, prob.U):          # upper limits
        rows.append(row(y=A_nut[j])); lo.append(-np.inf); hi.append(ul)
    if np.isfinite(prob.E_max):                     # energy <= ENERGY_MAX_PCT % AKG
        rows.append(row(y=A_nut[prob.e_idx])); lo.append(-np.inf); hi.append(prob.E_max)
    if ANIMAL_OVER_PLANT_G is not None:             # animal g >= plant g (+ margin, 0 g)
        ap = (prob.posisi == ANIMAL).astype(float) - (prob.posisi == PLANT).astype(float)
        rows.append(row(y=ap)); lo.append(ANIMAL_OVER_PLANT_G / unit); hi.append(np.inf)
    cost_c = row(y=prob.price * unit)               # Rp
    if budget is not None:                          # app: cost <= budget
        rows.append(cost_c); lo.append(-np.inf); hi.append(budget)
    codes = prob.data["kode"].to_numpy()
    for S in differ_from:                           # app: at least one food outside each earlier menu
        rows.append(row(u=(~np.isin(codes, list(S))).astype(float))); lo.append(1.0); hi.append(np.inf)

    integrality = np.r_[np.ones(n), np.ones(n) if prob.step else np.zeros(n), np.zeros(nv - 2 * n)]
    mu = np.where(np.isin(prob.posisi, list(set(once) | set(NO_REPEAT_POSITIONS))), np.minimum(m, 1.0), m)  # no repeat
    lb = np.zeros(nv)
    lb[np.where(np.isin(codes, list(must)))[0]] = 1.0                    # app: must-have foods
    ub = np.r_[mu, mu * ymax, np.ones(nv - 2 * n)]  # z and s_j in [0, 1]

    stages = []                                     # objectives, solved in this order
    if maxmin:
        stages += [row(extra={iz: -1.0}), row(extra={iz + 1 + jj: 1.0 for jj in range(k)})]   # max z, min sum s
    if len(prefer_new):
        stages.append(row(u=np.isin(codes, list(prefer_new)).astype(float)))   # fewest repeated foods
    stages.append(cost_c if obj_y is None else row(y=obj_y))   # cheapest (or the caller's objective)

    t0, r, optimal = time.perf_counter(), None, True
    for st_i, c in enumerate(stages):
        r = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integrality,
                 bounds=Bounds(lb, ub), options=dict(time_limit=time_limit, disp=False))
        if r.x is None:                             # no feasible menu
            break
        optimal &= r.status == 0
        if st_i < len(stages) - 1:                  # keep this optimum while solving the next objective
            rows.append(c); lo.append(-np.inf); hi.append(float(c @ r.x) + 1e-6 * max(1.0, abs(float(c @ r.x))))
    out = dict(status=r.message, optimal=bool(optimal and r.x is not None), seconds=time.perf_counter() - t0)
    if r.x is None:
        return out | dict(feasible=False, cost=np.nan)
    u, y = np.round(r.x[:n]).astype(int), r.x[n:2 * n]
    F, G = np.empty(prob.Q, int), np.empty(prob.Q)
    for pos in slots:                               # split each food's total over its positions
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
    ev = prob.evaluate_plan(F[None], G[None])       # re-check with the shared evaluation
    out |= dict(F=F, G=G, cost=float(ev["cost"][0]), feasible=bool(ev["feasible"][0]))
    if maxmin:
        out["min_pct"] = 100 * float(r.x[iz])       # lowest % AKG reached
    return out


# ---------------------------------------------------------------- #5.4 metaheuristics
@dataclass
class RunResult:                                    # result of one metaheuristic run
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
    # indices best -> worst: feasible by cost, then infeasible by violation
    infeasible = v > TOL
    return np.lexsort((np.where(infeasible, v, f), infeasible))


def deb_better(fa, va, fb, vb):
    # Deb's rule: a beats b if (a feasible, b not) or (both feasible, a cheaper) or (both infeasible, a violates less)
    fa_ok, fb_ok = va <= TOL, vb <= TOL
    return (fa_ok & ~fb_ok) | (fa_ok & fb_ok & (fa < fb)) | (~fa_ok & ~fb_ok & (va < vb))


class Tracker:
    # keeps the best menu ever seen and the convergence history
    def __init__(self, prob, max_evals):
        self.prob, self.max_evals = prob, max_evals
        self.Z, self.f, self.v = None, np.inf, np.inf
        self.hist_evals, self.hist_cost = [], []

    def update(self, Z, ev):
        i = deb_order(ev["cost"], ev["violation"])[0]   # best of this iteration
        if self.Z is None or deb_better(ev["cost"][i], ev["violation"][i], self.f, self.v):
            self.Z, self.f, self.v = Z[i].copy(), ev["cost"][i], ev["violation"][i]
        self.hist_evals.append(self.prob.n_evals)
        self.hist_cost.append(self.f if self.v <= TOL else np.nan)

    def done(self):
        return self.prob.n_evals >= self.max_evals  # budget used up

    def result(self, t0):
        F, G = self.prob.decode(self.Z[None])
        return RunResult(float(self.f), float(self.v), bool(self.v <= TOL), F[0], G[0], self.prob.n_evals,
                         time.perf_counter() - t0, self.hist_evals, self.hist_cost)


def run_pso(prob, seed, max_evals, pop, w_max, w_min, c1, c2, vmax_frac):
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    prob.n_evals, tr = 0, Tracker(prob, max_evals)
    iters = max(1, int(np.ceil((max_evals - pop) / pop)))   # inertia schedule spans the whole budget
    Z = rng.uniform(size=(pop, prob.n_genes)); V = rng.uniform(-vmax_frac, vmax_frac, size=Z.shape)   # random start
    ev = prob.evaluate(Z); tr.update(Z, ev)
    pZ, pf, pv = Z.copy(), ev["cost"].copy(), ev["violation"].copy()   # personal bests
    for t in range(iters):
        if tr.done():
            break
        w = w_max - (w_max - w_min) * t / max(1, iters - 1)   # inertia w_max -> w_min
        r1, r2 = rng.uniform(size=Z.shape), rng.uniform(size=Z.shape)
        # inertia + pull to personal best + pull to swarm best, clipped
        V = np.clip(w * V + c1 * r1 * (pZ - Z) + c2 * r2 * (tr.Z[None, :] - Z), -vmax_frac, vmax_frac)
        Z = np.clip(Z + V, 0.0, 1.0)
        ev = prob.evaluate(Z)
        better = deb_better(ev["cost"], ev["violation"], pf, pv)
        pZ[better], pf[better], pv[better] = Z[better], ev["cost"][better], ev["violation"][better]
        tr.update(Z, ev)
    return tr.result(t0)


def tournament(f, v, rng, n, k):
    # n parents, each the best (Deb rank) of k random individuals
    rank = np.empty(len(f), int)
    rank[deb_order(f, v)] = np.arange(len(f))
    cand = rng.integers(0, len(f), size=(n, k))
    return cand[np.arange(n), np.argmin(rank[cand], axis=1)]


def crossover(P1, P2, pc, rng, kind):
    n_pairs, n = P1.shape
    if kind == "uniform":                           # each gene from either parent
        child = np.where(rng.uniform(size=(n_pairs, n)) < 0.5, P2, P1)
    else:                                           # single point: P1 before the cut, P2 after
        child = np.where(np.arange(n)[None, :] >= rng.integers(1, n, size=(n_pairs, 1)), P2, P1)
    return np.where(rng.uniform(size=(n_pairs, 1)) < pc, child, P1)   # crossover with probability pc


def mutate(Z, pm, sigma, rng):
    hit = rng.uniform(size=Z.shape) < pm            # genes hit with probability pm
    return np.clip(np.where(hit, Z + rng.normal(0.0, sigma, size=Z.shape), Z), 0.0, 1.0)   # + Gaussian noise


def run_ga(prob, seed, max_evals, pop, pc, pm_genes, sigma, tournament_k, elitism, crossover_kind):
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    prob.n_evals, tr = 0, Tracker(prob, max_evals)
    Z = rng.uniform(size=(pop, prob.n_genes))       # random initial population
    ev = prob.evaluate(Z); tr.update(Z, ev)
    while not tr.done():
        par = tournament(ev["cost"], ev["violation"], rng, pop, tournament_k)   # selection
        children = mutate(crossover(Z[par], Z[np.roll(par, -1)], pc, rng, crossover_kind),
                          pm_genes / prob.n_genes, sigma, rng)                   # crossover + mutation
        elite = deb_order(ev["cost"], ev["violation"])[:elitism]
        children[rng.choice(pop, size=len(elite), replace=False)] = Z[elite]    # elitism
        Z = children
        ev = prob.evaluate(Z); tr.update(Z, ev)
    return tr.result(t0)


BITS = 12          # notebook #5.4: 2^12 = 4096 >= largest number of options (3495)
BIT_W = 2.0 ** np.arange(BITS - 1, -1, -1)          # bit place values


def bits_to_genes(X, n_genes):
    ints = X.reshape(len(X), n_genes, BITS) @ BIT_W   # 12 bits -> integer per gene
    return (ints + 0.5) / 2 ** BITS                   # -> gene in [0, 1]


def run_bpso(prob, seed, max_evals, pop, c1, c2, vmax):
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    prob.n_evals, tr = 0, Tracker(prob, max_evals)
    nb = prob.n_genes * BITS
    X = (rng.uniform(size=(pop, nb)) < 0.5).astype(float)   # random bits
    V = rng.uniform(-vmax, vmax, size=X.shape)
    Z = bits_to_genes(X, prob.n_genes)
    ev = prob.evaluate(Z); tr.update(Z, ev)
    pX, pf, pv = X.copy(), ev["cost"].copy(), ev["violation"].copy()
    while not tr.done():
        g = deb_order(pf, pv)[0]                    # swarm best
        r1, r2 = rng.uniform(size=X.shape), rng.uniform(size=X.shape)
        V = np.clip(V + c1 * r1 * (pX - X) + c2 * r2 * (pX[g][None, :] - X), -vmax, vmax)
        X = (rng.uniform(size=X.shape) < 1.0 / (1.0 + np.exp(-V))).astype(float)   # bit = 1 with prob. sigmoid(V)
        Z = bits_to_genes(X, prob.n_genes)
        ev = prob.evaluate(Z)
        better = deb_better(ev["cost"], ev["violation"], pf, pv)
        pX[better], pf[better], pv[better] = X[better], ev["cost"][better], ev["violation"][better]
        tr.update(Z, ev)
    return tr.result(t0)


RUNNERS = {"pso": run_pso, "ga": run_ga, "bpso": run_bpso}


# ---------------------------------------------------------------- app layer
EGG_EDIBLE_G_PER_PIECE = {"HR011": 8.92, "HR002": 54.7, "HR001": 35.3, "HR008": 60.7}   # user's weights (NOTES 25.5)
PART_LABEL = {"pokok": "Makanan pokok", "lauk_hewani": "Lauk hewani", "lauk_nabati": "Lauk nabati",
              "sayur": "Sayur", "buah": "Buah"}


DIFFER_DEFAULT = ("lauk_hewani", "lauk_nabati", "sayur", "buah")   # parts that should differ (pokok may repeat)


def _rp(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def solve_day(age, algo="milp", avoid=(), must=(), seed=0, max_evals=MAX_EVALS, once=(), budget=None,
              prefer_new=(), differ_from=()):
    """One menu for one day. budget = Rp per day including cooking oil (None or 0 = no budget).
    Zone 2 (budget >= cheapest menu meeting AKG, or no budget): cheapest menu meeting AKG within the budget.
    Zone 1 (budget below it): best menu within the budget (maxmin, MILP), flagged short=True.
    Returns dict(ok, message, prob, F, G, cost, optimal, seconds, short, min_cost, min_pct)."""
    # drop avoided foods (a food that is both avoided and must stays)
    data = FOODS[~FOODS["kode"].isin(list(avoid)) | FOODS["kode"].isin(list(must))]
    try:
        prob = DayProblem(age, data=data, once=once)
    except ValueError as e:                         # a position has no food left
        return dict(ok=False, message=str(e))
    oil = OIL["rupiah_per_hari"]
    food_budget = budget - oil if budget else None  # the budget includes the oil
    base = solve_milp(prob, must=must, once=once)   # cheapest menu meeting AKG (no budget, no variety rule)
    if not base.get("feasible"):                    # proven by MILP: no menu exists for these choices
        return dict(ok=False, proven=True, message=explain_infeasible(prob, must=must, once=once))
    info = dict(prob=prob, min_cost=base["cost"] + oil, short=False, min_pct=100.0)

    if food_budget is not None and base["cost"] > food_budget + 1e-6:   # zone 1: budget below the minimum
        # MILP first: it proves whether any menu fits in the budget, and is the fallback for a metaheuristic
        r = solve_milp(prob, must=must, once=once, budget=food_budget, prefer_new=prefer_new,
                       differ_from=differ_from, maxmin=True)
        if r.get("F") is None:                     # not even the minimum portions fit in the budget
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
        # metaheuristic: budget, UL, energy cap and menu pattern stay hard (Deb violation); the AKG
        # shortfall becomes the objective (DayProblem.soft_akg)
        prob.budget, prob.soft_akg = food_budget, True
        m = RUNNERS[algo](prob, seed=seed, max_evals=max_evals, **TUNED[algo])
        prob.soft_akg = False
        if not m.feasible:                         # no menu within the budget found -> labelled MILP menu
            evals = f"{m.n_evals:,}".replace(",", ".")
            note = (f"{algo.upper()} tidak menemukan menu dalam anggaran yang memenuhi semua batasan "
                    f"dalam {evals} evaluasi. Ini sifat algoritma acak, bukan karena pilihan Anda. "
                    "Yang ditampilkan adalah hasil MILP.")
            return milp_short | dict(fallback=algo, fallback_note=note, seconds=r["seconds"] + m.seconds)
        cost = float((m.G * prob.price[m.F]).sum())   # Rp of the foods (m.cost is the shortfall objective)
        low = prob.nutrients(m.F, m.G).set_index("zat_gizi").loc[MIN_NUTS, "pct_AKG"].min()
        return info | dict(ok=True, F=m.F, G=m.G, cost=cost, optimal=False, seconds=r["seconds"] + m.seconds,
                           short=True, min_pct=float(min(low, 100.0)))

    def zone2_milp():                               # MILP in zone 2 (also the fallback for a failed metaheuristic)
        r = base
        if food_budget is not None or len(prefer_new) or len(differ_from):
            r = solve_milp(prob, must=must, once=once, budget=food_budget, prefer_new=prefer_new,
                           differ_from=differ_from)
        if not r.get("feasible"):                   # proven by MILP: no other menu (budget / earlier menus)
            msg = (f"Tidak ada menu lain yang memenuhi AKG dalam anggaran {_rp(budget)}." if budget else
                   "Tidak ada menu lain yang memenuhi AKG dengan pilihan bahan ini.")
            return dict(ok=False, proven=True, message=msg, min_cost=info["min_cost"])
        return info | dict(ok=True, F=r["F"], G=r["G"], cost=r["cost"], optimal=r["optimal"], seconds=r["seconds"])

    if algo == "milp":                              # zone 2
        return zone2_milp()

    prob.budget = food_budget                       # metaheuristic: cost above the budget = violation
    r = RUNNERS[algo](prob, seed=seed, max_evals=max_evals, **TUNED[algo])   # metaheuristic with tuned params
    if r.feasible:
        return info | dict(ok=True, F=r.F, G=r.G, cost=r.cost, optimal=False, seconds=r.seconds)
    # the metaheuristic found no feasible menu (a property of random search, not of the user's input: MILP above
    # proved a menu exists). Fallback: the MILP menu, clearly labelled. Not a hybrid: nothing passes between them.
    prob.budget = None
    fb = zone2_milp()
    evals = f"{r.n_evals:,}".replace(",", ".")      # Indonesian thousands separator
    note = (f"{algo.upper()} tidak menemukan menu yang memenuhi semua batasan dalam {evals} evaluasi. "
            "Ini sifat algoritma acak (tidak menjamin menemukan menu), bukan karena pilihan Anda: "
            "menu yang memenuhi semua batasan memang ada.")
    if not fb["ok"]:                                # no other menu exists at all (proven by MILP)
        return fb
    return fb | dict(fallback=algo, fallback_note=note + " Yang ditampilkan adalah hasil MILP.",
                     seconds=fb["seconds"] + r.seconds)


NUT_NAME = {"energi_kkal": "energi", "protein_g": "protein", "lemak_g": "lemak", "karbohidrat_g": "karbohidrat",
            "serat_g": "serat", "kalsium_mg": "kalsium", "fosfor_mg": "fosfor", "besi_mg": "besi",
            "natrium_mg": "natrium", "kalium_mg": "kalium", "tembaga_mg": "tembaga", "seng_mg": "seng",
            "vitamin_a_re": "vitamin A", "thiamin_mg": "thiamin", "riboflavin_mg": "riboflavin",
            "niasin_mg": "niasin", "vitamin_c_mg": "vitamin C"}


def explain_infeasible(prob, must=(), once=()):
    """Message when MILP proves that no menu meets every constraint.
    Like Optifood's "problem nutrients": each AKG nutrient is maximised alone (menu pattern, UL, energy cap and
    must-have foods kept; other AKG minimums dropped). A nutrient whose maximum is below 100 % AKG cannot be met
    with the remaining foods. If every nutrient can be met alone, the conflict is between nutrients."""
    if solve_milp(prob, must=must, once=once, akg_min=False).get("F") is None:   # pattern / UL / energy fail
        return ("Tidak ada menu yang mungkin dengan pilihan bahan ini (dibuktikan MILP): bahan yang tersisa tidak "
                "cukup untuk mengisi pola menu (3 makan utama + 2 buah, lauk/sayur/buah tidak berulang) tanpa "
                "melewati batas atas (UL) atau batas energi. "
                + ("Coba kurangi daftar Wajib ada atau daftar Hindari." if len(must) else
                   "Coba kurangi daftar Hindari."))
    unit = prob.step or 1.0
    low = []
    for jj, j in enumerate(prob.min_idx):           # maximise one nutrient at a time
        a_j = prob.A[:, j] * unit                   # nutrient per 5-g step of each food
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
    # food codes of a menu (optionally only of some parts)
    used = r["prob"].data.loc[r["F"]]
    return set(used["kode"] if parts is None else used.loc[used["posisi"].isin(parts), "kode"])


MAX_MENUS = 10      # app default limit of alternative menus per click (± 6 s per MILP menu); the user may raise it


def alternatives(age, n=MAX_MENUS, differ=DIFFER_DEFAULT, algo="milp", avoid=(), must=(), seed=0, once=(),
                 budget=None):
    """Up to n different menus for one day, each within the budget: the budget buys variety.
    Within one day variety is already fixed by the menu pattern (lauk/sayur/buah never repeat), so a bigger budget
    adds variety through more alternative menus with foods not shown yet.
    MILP: each later menu uses as few foods of the `differ` parts already shown as possible (then cheapest) and is
    never the same menu. Metaheuristics: those foods are banned (the old rule).
    Stops at the first menu that cannot be made, or (no_new=True) at the first menu that brings no new food of the
    `differ` parts (all parts if `differ` is empty): from there on the budget cannot buy more variety."""
    out, shown, menus, banned = [], set(), [], set(avoid)
    for k in range(n):
        r = solve_day(age, algo, avoid=banned, must=must, seed=seed + k, once=once, budget=budget,
                      prefer_new=shown - set(must), differ_from=menus)
        if not r["ok"]:                             # stop at the first menu that cannot be made
            r["message"] = f"Menu {k + 1}: {r['message']}"
            out.append(r)
            break
        if k and not (_codes(r, differ or None) - shown - set(must)):   # nothing new: stop here
            where = f"dalam anggaran {_rp(budget)}" if budget else "dengan pilihan bahan ini"
            out.append(dict(ok=False, no_new=True, min_cost=r.get("min_cost"),
                            message=f"Tidak ada menu lain {where} yang membawa bahan baru."))
            break
        out.append(r)
        shown |= _codes(r, differ or None)
        menus.append(_codes(r))
        if algo != "milp":
            banned |= _codes(r, differ or None) - set(must)   # metaheuristics: ban them for later menus
    return out


def week_plan(age, days=7, differ=DIFFER_DEFAULT, window=1, algo="milp", avoid=(), must=(), seed=0, once=(),
              budget=None):
    """Day by day: day d uses as few foods of the `differ` parts of the last `window` days as possible (MILP; banned
    for metaheuristics), within the budget. Each day is solved alone; this is not one optimum over the week."""
    out, recent = [], []                            # recent = foods used in the last `window` days
    for d in range(days):
        prev = set().union(*recent) if recent else set()
        banned = set(avoid) | (prev if algo != "milp" else set())
        r = solve_day(age, algo, avoid=banned, must=must, seed=seed + d, once=once, budget=budget,
                      prefer_new=prev - set(must))
        if not r["ok"]:
            r["message"] = f"Hari {d + 1}: {r['message']}"
            out.append(r)
            break
        out.append(r)
        # remember today's foods of the `differ` parts, keep only the last `window` days
        recent = (recent + [_codes(r, differ) - set(must)])[-window:] if window else []
    return out


def variety(menus, parts=DIFFER_DEFAULT):
    """Variety the menus offer together: distinct foods of `parts` and distinct animal foods (app summary)."""
    return dict(bahan=len(set().union(set(), *[_codes(r, parts) for r in menus])),
                hewani=len(set().union(set(), *[_codes(r, ("lauk_hewani",)) for r in menus])))


def pieces(kode, gram_dimakan):
    # grams of egg -> approximate number of eggs (None for other foods)
    w = EGG_EDIBLE_G_PER_PIECE.get(kode)
    return round(gram_dimakan / w, 1) if w else None


def shopping_list(menu):
    # one row per food: total grams eaten / to buy and Rp over the day, most expensive first
    s = (menu.groupby(["kode", "nama_bahan"], as_index=False)
         .agg(gram_dimakan=("gram_dimakan", "sum"), gram_beli=("gram_beli", "sum"), rupiah=("rupiah", "sum")))
    return s.sort_values("rupiah", ascending=False).reset_index(drop=True)
