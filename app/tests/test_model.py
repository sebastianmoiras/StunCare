# Tes model dan aplikasi, hasil MILP di aplikasi harus sama dengan notebook (#5.3)

import sys
from itertools import combinations
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import model as M

BUDGET = 20_000

# anggaran yang pas dengan menu termurah
TIGHT_BUDGET = M.CFG["MILP_COST"]["1-3"] + M.OIL_COST + 1

# jumlah bahan yang sama paling banyak dari semua pasangan menu
def most_shared(menus):
    used = [M.food_codes(r, M.DIFFER_PARTS) for r in menus]
    return max(len(a & b) for a, b in combinations(used, 2))

# buka halaman Recommendation, pilih variasi, geser anggaran, lalu tekan Buat menu
def run_app(budget, variasi="Sebagian beda"):
    at = AppTest.from_file(str(APP / "menu.py"), default_timeout=300).run()
    at.button_group[0].set_value(variasi).run()
    at.select_slider[0].set_value(budget).run()
    at.button[0].click().run()
    assert not at.exception
    return at

@pytest.mark.parametrize("age", M.AGES)
def test_milp_same_optimum_as_notebook(age):
    r = M.solve_day(age)
    assert r["ok"] and r["optimal"] and not r["short"]
    assert abs(r["cost"] - M.CFG["MILP_COST"][age]) < 0.01

def test_menu_follows_all_constraints():
    r = M.solve_day("1-3", budget=BUDGET)
    cost, violation = M.evaluate_plan(r["prob"], r["F"][None], r["G"][None])
    assert violation[0] <= M.TOL
    assert abs(cost[0] - r["cost"]) < 0.01

# angka acuan dihitung MILP tanpa batas anggaran, menu ke-5 udah gak ada di kedua umur
@pytest.mark.parametrize("age, biaya", [("1-3", [17_579, 24_599, 35_551, 49_335]), ("4-6", [16_627, 22_014, 27_478, 41_409])])
def test_alternatives_use_new_foods(age, biaya):
    menus, message, _, failed = M.alternatives(age, 5, variation="semua")
    assert [round(r["cost"] + M.OIL_COST) for r in menus] == biaya
    assert message and not failed
    assert most_shared(menus) == 0

# angka acuan dihitung MILP tanpa batas anggaran
@pytest.mark.parametrize("age, biaya", [
    ("1-3", [17_579, 17_786, 18_358, 18_702, 18_818]),
    ("4-6", [16_627, 16_905, 17_465, 17_551, 17_843]),
])
def test_partial_variation_differs_from_every_menu(age, biaya):
    menus, _, _, _ = M.alternatives(age, 5)
    assert [round(r["cost"] + M.OIL_COST) for r in menus] == biaya
    assert most_shared(menus) <= M.MAX_SAME == 7

# bahan wajib lebih dari 7, batas bahan yang sama ikut naik
def test_partial_variation_with_many_must_foods():
    must = sorted(M.food_codes(M.solve_day("1-3"), M.DIFFER_PARTS))[:8]
    menus, _, _, _ = M.alternatives("1-3", 2, must=must)
    assert len(menus) == 2 and most_shared(menus) == 8
    assert all(set(must) <= M.food_codes(r) for r in menus)

def test_number_of_menus_does_not_change_prices():
    dua, _, _, _ = M.alternatives("1-3", 2, budget=50_000)
    empat, _, _, _ = M.alternatives("1-3", 4, budget=50_000)
    assert [r["cost"] for r in dua] == [r["cost"] for r in empat[:2]]

def test_must_food_stays_in_every_menu():
    must = M.FOODS.query("posisi == 'sayur'")["kode"].iloc[0]
    menus, _, _, _ = M.alternatives("1-3", 2, must=[must], budget=60_000, variation="semua")
    assert len(menus) == 2 and all(must in M.food_codes(r) for r in menus)

def test_must_and_avoid():
    must = M.FOODS.query("posisi == 'sayur'")["kode"].iloc[0]
    r = M.solve_day("4-6", must=[must], avoid=["GR074"])
    assert must in M.food_codes(r)
    assert "GR074" not in M.food_codes(r)

@pytest.mark.parametrize("pos", ["buah", "lauk_hewani"])
def test_all_foods_of_one_part_avoided(pos):
    r = M.solve_day("1-3", avoid=M.FOODS.query("posisi == @pos")["kode"])
    assert not r["ok"] and "tidak cukup" in r["message"]

def test_infeasible_names_the_problem_nutrient():
    # sisakan 6 bahan rendah serat per posisi supaya AKG serat gak mungkin terpenuhi
    F = M.FOODS
    low_fiber = set(F.sort_values("serat_g").groupby("posisi").head(6)["kode"])
    keep = low_fiber | set(F.query("posisi == 'lauk_hewani'")["kode"])
    r = M.solve_day("1-3", avoid=set(F["kode"]) - keep)
    assert not r["ok"]
    assert "Serat" in r["message"] and "dibuktikan MILP" in r["message"]

def test_budget_below_minimum_gives_best_menu_within_budget():
    r = M.solve_day("1-3", budget=15_000)
    assert r["ok"] and r["short"]
    assert r["cost"] + M.OIL_COST <= 15_000 + 0.01
    assert r["min_pct"] < 100 and r["min_cost"] > 15_000

    # batas atas tetap gak boleh dilewati
    gizi = M.nutrient_table(r["prob"], r["F"], r["G"]).dropna()
    assert (gizi["total"] <= gizi["batas_atas"] + 0.001).all()

def test_budget_too_small_for_minimum_portions():
    r = M.solve_day("1-3", budget=5_000)
    assert not r["ok"] and "porsi minimum" in r["message"]

def test_bigger_budget_gives_more_menus():
    tight, message, _, _ = M.alternatives("1-3", budget=TIGHT_BUDGET, variation="semua")
    loose, _, _, _ = M.alternatives("1-3", budget=30_000, variation="semua")
    assert len(tight) == 1 and len(loose) == 2 and message
    assert all(r["cost"] + M.OIL_COST <= 30_000 + 0.01 for r in loose)

def test_budget_below_minimum_gives_one_menu():
    menus, _, min_cost, failed = M.alternatives("1-3", budget=16_000)
    assert len(menus) == 1 and menus[0]["short"] and min_cost > 16_000 and not failed

def test_home_button_opens_menu_page():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "StunCare"
    at.button(key="menu_atas").click().run()
    assert not at.exception and at.title[0].value == "Buat menu"

# angka di halaman Model Evaluation harus sama dengan tabel #6.1 dan #6.4 di notebook
def test_evaluation_page_matches_notebook():
    at = AppTest.from_file(str(APP / "evaluasi.py"), default_timeout=60).run()
    assert not at.exception
    angka = {m.label: m.value for m in at.metric[:4]}
    assert angka == {"MILP (optimal)": "Rp 17.579", "GA": "+5,1 %", "BPSO": "+12,6 %", "PSO": "+95,2 %"}

    at.button_group[0].set_value("4-6").run()
    assert not at.exception
    assert [m.value for m in at.metric[1:4]] == ["+5,8 %", "+8,5 %", "+72,6 %"]
    hasil = {m.label: m.value for m in at.metric}
    assert hasil["GA vs PSO"] == "GA lebih baik" and hasil["GA vs BPSO"] == "Seri"

def test_streamlit_app_runs():
    at = run_app(20_000)
    assert at.slider[1].max == 10
    assert any("mencukupi" in m.value for m in at.markdown)
    assert any("beda minimal 7 dari 14" in m.value for m in at.markdown)

def test_streamlit_app_all_different():
    at = run_app(30_000, "Semua beda")
    assert at.slider[1].max == 4
    assert any("lauk, sayur, dan buah yang belum muncul" in m.value for m in at.markdown)

def test_streamlit_app_with_small_budget():
    at = run_app(15_000)
    assert any("belum memenuhi AKG" in w.value for w in at.warning)

# ==== Tes metaheuristik (nama tesnya diawali test_meta) ====

def test_meta_ga_runs_with_tuned_params():
    r = M.solve_day("1-3", "ga", max_evals=20_000)
    assert r["ok"]

# evaluasinya sengaja terlalu sedikit, hasilnya harus gagal dan gak diganti menu MILP
@pytest.mark.parametrize("algo, budget, evals", [("ga", BUDGET, 200), ("ga", 16_000, 200), ("pso", 16_000, 20_000)])
def test_meta_failed_is_reported_as_failed(algo, budget, evals):
    r = M.solve_day("1-3", algo, budget=budget, max_evals=evals)
    assert not r["ok"] and r["failed"] and "F" not in r
    assert f"{algo.upper()} tidak menemukan menu" in r["message"]

def test_meta_failed_stops_without_milp_menu():
    # PSO gak pernah berhasil di anggaran Rp 20.000
    menus, message, _, failed = M.alternatives("1-3", 2, algo="pso", budget=BUDGET)
    assert not menus and failed
    assert "PSO tidak menemukan menu" in message

# aturannya harus sama dengan MILP: AKG terpenuhi, dalam anggaran, dan bahan yang sama gak lewat batas
@pytest.mark.parametrize("variation, batas", [("sebagian", 7), ("semua", 0)])
@pytest.mark.parametrize("algo", ["ga", "bpso", "pso"])
def test_meta_same_variation_rules_as_milp(algo, variation, batas):
    menus, _, _, failed = M.alternatives("1-3", 2, algo=algo, budget=60_000, variation=variation)
    assert menus and (len(menus) == 2 or failed)
    for r in menus:
        assert r["min_pct"] >= 99.95 and r["cost"] + M.OIL_COST <= 60_000 + 0.01
    assert len(menus) == 1 or most_shared(menus) <= batas

def test_meta_must_food_is_included():
    must = M.FOODS.query("posisi == 'sayur'")["kode"].iloc[0]
    r = M.solve_day("1-3", "ga", must=[must], budget=60_000, max_evals=100_000)
    assert r["ok"] and must in M.food_codes(r)

@pytest.mark.parametrize("algo, evals", [("ga", 20_000), ("bpso", M.MAX_EVALS)])
def test_meta_budget_below_minimum(algo, evals):
    r = M.solve_day("1-3", algo, budget=16_000, max_evals=evals)
    assert r["ok"] and r["short"]
    assert r["cost"] + M.OIL_COST <= 16_000 + 0.01

    # hasil metaheuristik gak mungkin lebih baik dari MILP
    best = M.solve_day("1-3", budget=16_000)
    assert r["min_pct"] <= best["min_pct"] + 1e-6
