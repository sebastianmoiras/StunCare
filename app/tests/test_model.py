"""The app model must give the same optimum as the thesis notebook (#5.3), and the app must run."""
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import model as M  # noqa: E402


@pytest.mark.parametrize("age", M.AGES)
def test_milp_same_optimum_as_notebook(age):
    r = M.solve_day(age)
    assert r["ok"] and r["optimal"]
    assert abs(r["cost"] - M.CFG["MILP_COST"][age]) < 0.01


def test_alternatives_differ_in_chosen_parts():
    alts = M.alternatives("1-3", 3, differ=("lauk_hewani", "sayur"))
    assert all(a["ok"] for a in alts)
    used = [set(a["prob"].data.loc[a["F"]].query("posisi in ['lauk_hewani', 'sayur']")["kode"]) for a in alts]
    assert not (used[0] & used[1]) and not (used[0] & used[2]) and not (used[1] & used[2])
    assert alts[0]["cost"] <= alts[1]["cost"] <= alts[2]["cost"]


def test_must_and_avoid():
    must = M.FOODS.query("posisi == 'sayur'")["kode"].iloc[0]
    r = M.solve_day("4-6", must=[must], avoid=["GR074"])
    codes = set(r["prob"].data.loc[r["F"], "kode"])
    assert r["ok"] and must in codes and "GR074" not in codes


def test_week_no_repeat_from_yesterday():
    wk = M.week_plan("1-3", days=3, differ=("lauk_hewani",), window=1)
    animal = [set(w["prob"].data.loc[w["F"]].query("posisi == 'lauk_hewani'")["kode"]) for w in wk]
    assert not (animal[0] & animal[1]) and not (animal[1] & animal[2])


def test_ga_runs_with_tuned_params():
    r = M.solve_day("1-3", "ga", seed=0, max_evals=20_000)
    assert r["ok"]                                  # a GA menu, or the labelled MILP fallback


def test_failed_metaheuristic_falls_back_to_milp():
    # 200 evaluations: GA cannot find a feasible menu -> MILP menu, labelled, never blamed on the user's input
    r = M.solve_day("1-3", "ga", seed=0, max_evals=200)
    assert r["ok"] and r["fallback"] == "ga" and r["optimal"]
    assert abs(r["cost"] - M.CFG["MILP_COST"]["1-3"]) < 0.01
    assert "bukan karena pilihan Anda" in r["fallback_note"] and "MILP" in r["fallback_note"]


def test_proven_infeasible_names_the_problem_nutrient():
    # keep only the 6 lowest-fibre foods per part (all animal foods kept): MILP proves fibre cannot reach AKG
    F = M.FOODS
    keep = (set(F.sort_values("serat_g").groupby("posisi").head(6)["kode"])
            | set(F.query("posisi == 'lauk_hewani'")["kode"]))
    for algo in ("milp", "ga"):                     # same proven message whatever the method
        r = M.solve_day("1-3", algo, avoid=set(F["kode"]) - keep, max_evals=2_000)
        assert not r["ok"] and r["proven"] and "serat" in r["message"] and "dibuktikan MILP" in r["message"]


def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert at.button[0].disabled                    # no budget -> the button is off
    at.number_input[0].set_value(20_000).run()
    at.button[0].click().run()
    assert not at.exception
    assert 1 <= len(at.selectbox[-1].options) <= M.MAX_MENUS   # menu chooser below the overview table
    assert any("jenis lauk, sayur, dan buah" in i.value for i in at.info)


def test_streamlit_week_mode():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=180)
    at.run()
    at.radio[0].set_value("7 hari").run()
    at.number_input[0].set_value(25_000).run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.tabs) == 7


# ---------------------------------------------------------------- budget (16-12-2026)
OIL_RP = M.OIL["rupiah_per_hari"]


def test_budget_below_minimum_gives_best_menu_within_budget():
    r = M.solve_day("1-3", budget=15_000)
    assert r["ok"] and r["short"]
    assert r["cost"] + OIL_RP <= 16_000 + 1e-6
    assert 0 < r["min_pct"] < 100 and r["min_cost"] > 15_000
    nut = r["prob"].nutrients(r["F"], r["G"])
    assert nut["total"].le(nut["UL"].fillna(float("inf")) + 1e-6).all()   # UL still respected


def test_budget_too_small_for_minimum_portions():
    r = M.solve_day("1-3", budget=5_000)
    assert not r["ok"] and "porsi minimum" in r["message"]


def test_bigger_budget_gives_more_menus_all_within_budget():
    # tight = just above the cheapest AKG menu (food + oil), derived from the model so a price update cannot break it
    tight_budget = M.CFG["MILP_COST"]["1-3"] + OIL_RP + 1
    tight = M.alternatives("1-3", 3, budget=tight_budget)
    loose = M.alternatives("1-3", 3, budget=20_000)
    n_tight, n_loose = sum(a["ok"] for a in tight), sum(a["ok"] for a in loose)
    assert n_tight < n_loose == 3
    for a in tight + loose:
        if a["ok"]:
            assert not a["short"] and a["cost"] + OIL_RP <= (tight_budget if a in tight else 20_000) + 1e-6
    codes = [frozenset(M._codes(a)) for a in loose]
    assert len(set(codes)) == 3                     # three different menus


def test_no_budget_is_notebook_model():
    r = M.solve_day("4-6", budget=None)
    assert r["ok"] and not r["short"] and abs(r["cost"] - M.CFG["MILP_COST"]["4-6"]) < 0.01


def test_streamlit_app_with_small_budget():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300)
    at.run()
    at.number_input[0].set_value(15_000).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("belum memenuhi AKG" in w.value for w in at.warning)


def test_budget_buys_variety():
    # 19-12-2026: more budget -> more distinct foods over the menus; stops when no new food fits
    tight_budget = M.CFG["MILP_COST"]["1-3"] + OIL_RP + 1
    tight = M.alternatives("1-3", budget=tight_budget)
    loose = M.alternatives("1-3", budget=20_000)
    v_tight = M.variety([a for a in tight if a["ok"]])
    v_loose = M.variety([a for a in loose if a["ok"]])
    assert v_tight["bahan"] < v_loose["bahan"]
    assert len([a for a in loose if a["ok"]]) <= M.MAX_MENUS
    assert tight[-1].get("no_new") or not tight[-1]["ok"]   # tight budget: stops early with a reason


@pytest.mark.parametrize("algo", ["ga", "bpso", "pso"])
def test_budget_below_minimum_metaheuristics(algo):
    # 20-12-2026: budget below the cheapest AKG menu -> every method gives a menu within the budget, flagged short,
    # with the lowest % AKG reported (a metaheuristic that finds nothing falls back to the labelled MILP menu)
    r = M.solve_day("1-3", algo, budget=16_000, max_evals=20_000)
    assert r["ok"] and r["short"] and 0 < r["min_pct"] < 100
    assert r["cost"] + OIL_RP <= 16_000 + 1e-6
    assert r.get("fallback") in (None, algo)
    milp = M.solve_day("1-3", budget=16_000)
    assert r["min_pct"] <= milp["min_pct"] + 1e-6   # MILP is the exact optimum of the same objective
