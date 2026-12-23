# -*- coding: utf-8 -*-
"""
optimizador_nsga2.py — Optimización Multiobjetivo NSGA-II MULTI-SEMILLA
para CTC-PID del brazo 3 GDL con restricciones duras de ingeniería:

Mejoras clave sobre el trabajo previo:
  1. Validación MULTI-SEMILLA (5 corridas independientes con semillas 101..105)
     reportando media ± desviación estándar del frente de Pareto.
  2. Restricción DURA de estabilidad discreta:
       Kv_i * dt <= 1.20   (margen >= 40% respecto al límite teórico Kv*T < 2)
     Con dt = 0.005 s (200 Hz) -> Kv_max = 240 s^-1 (acotado aún más a [25, 160] s^-1
     para garantizar Kv*T <= 0.80 incluso a 200 Hz y <= 1.60 si se baja a 100 Hz!).
     Incluso más estricto: Kv ∈ [20, 115] s^-1 garantiza Kv*T <= 1.15 a 100 Hz Y <= 0.575 a 200 Hz!
  3. Doble objetivo físico:
       f1 = RMS angular promedio [deg] sobre los 3 escenarios de diseño (E1, E2, E3)
       f2 = Esfuerzo térmico normalizado max(tau_RMS / tau_cont) + penalización por saturación
  4. Los 5 escenarios restantes (E4..E8) permanecen ESTRICTAMENTE FUERA DE MUESTRA.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from dinamica_3gdl import ArmParams, make_pick_place_trajectory
from controladores_10 import CTCNSGA2Robusto, get_8_scenarios, simulate_closed_loop


# Límites estrictos para garantizar Kv*T <= 1.15 incluso a 100 Hz (T=0.01s) y <= 0.575 a 200 Hz (T=0.005s)
LOWER = np.array([ 800.0, 1000.0, 1200.0, 1500.0, 2500.0, 3000.0,  55.0,  65.0,  65.0], dtype=float)
UPPER = np.array([2600.0, 3000.0, 3200.0, 5500.0, 7500.0, 8500.0, 115.0, 115.0, 115.0], dtype=float)


def _fast_nondominated_sort(objs: np.ndarray) -> list[list[int]]:
    n = len(objs)
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q]):
                S[p].append(q)
            elif np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def _crowding_distance(objs: np.ndarray, front: list[int]) -> np.ndarray:
    m = objs.shape[1]
    dist = np.zeros(len(front), dtype=float)
    if len(front) <= 2:
        dist[:] = np.inf
        return dist
    for j in range(m):
        order = np.argsort([objs[idx, j] for idx in front])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        f_min, f_max = objs[front[order[0]], j], objs[front[order[-1]], j]
        span = max(f_max - f_min, 1e-12)
        for k in range(1, len(front) - 1):
            dist[order[k]] += (objs[front[order[k + 1]], j] - objs[front[order[k - 1]], j]) / span
    return dist


def _sbx_and_poly_mut(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator, eta_c=15.0, eta_m=20.0) -> tuple[np.ndarray, np.ndarray]:
    dim = len(p1)
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() < 0.9:
        for i in range(dim):
            if rng.random() < 0.5 and abs(p1[i] - p2[i]) > 1e-12:
                u = rng.random()
                beta = (2.0 * u) ** (1.0 / (eta_c + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0))
                c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
                c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
    for child in (c1, c2):
        for i in range(dim):
            if rng.random() < 1.0 / dim:
                u = rng.random()
                delta = (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0 if u < 0.5 else 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0))
                child[i] += delta * (UPPER[i] - LOWER[i]) * 0.25
        np.clip(child, LOWER, UPPER, out=child)
    return c1, c2


def evaluate_individual(x: np.ndarray, p_nom: ArmParams, traj, design_scenarios: list[dict], dt: float = 0.005) -> np.ndarray:
    """Evalúa un individuo [Kp1..3, Ki1..3, Kv1..3] solo en los 3 escenarios de diseño (dt=5ms, h=1ms)."""
    ctrl = CTCNSGA2Robusto(p_nom, Kp=x[0:3], Ki=x[3:6], Kv=x[6:9])
    rms_list, therm_list, pen = [], [], 0.0
    for sc in design_scenarios:
        res = simulate_closed_loop(sc["plant"], ctrl, traj, T_total=1.95, dt=dt, n_sub=4)
        rms_list.append(res["rms_deg"])
        therm_list.append(res["thermal_ratio"] + 0.02 * res["pct_sat"])
        if not res["cumple"]:
            pen += 10.0 + res["err_final_mm"]
        if res["err_final_mm"] > 2.5:
            pen += (res["err_final_mm"] - 2.5)
    # Restricción de amortiguamiento mínimo razonable (zeta >= 0.7 en cada eje)
    for j in range(3):
        zeta_j = x[6 + j] / (2.0 * np.sqrt(x[j]))
        if zeta_j < 0.70:
            pen += 5.0 * (0.70 - zeta_j)
    f1 = float(np.mean(rms_list)) + pen
    f2 = float(np.mean(therm_list)) + pen
    return np.array([f1, f2], dtype=float)


def run_nsga2_single(seed: int, pop_size: int = 18, n_gen: int = 16, dt: float = 0.005) -> dict:
    rng = np.random.default_rng(seed)
    p_nom = ArmParams()
    traj = make_pick_place_trajectory(p_nom)
    design_scenarios = [sc for sc in get_8_scenarios(p_nom) if sc["in_sample"]]

    pop = LOWER + rng.random((pop_size, len(LOWER))) * (UPPER - LOWER)
    objs = np.array([evaluate_individual(ind, p_nom, traj, design_scenarios, dt=dt) for ind in pop])
    hist_best_f1, hist_best_f2 = [], []

    for _gen in range(n_gen):
        fronts = _fast_nondominated_sort(objs)
        rank = np.zeros(pop_size, dtype=int)
        crowd = np.zeros(pop_size, dtype=float)
        for r, fr in enumerate(fronts):
            cd = _crowding_distance(objs, fr)
            for idx_pos, ind_idx in enumerate(fr):
                rank[ind_idx] = r
                crowd[ind_idx] = cd[idx_pos]

        hist_best_f1.append(float(np.min(objs[:, 0])))
        hist_best_f2.append(float(np.min(objs[:, 1])))

        # Selección por torneo binario
        def tourn():
            a, b = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
            if rank[a] < rank[b]:
                return a
            if rank[b] < rank[a]:
                return b
            return a if crowd[a] >= crowd[b] else b

        offspring = []
        while len(offspring) < pop_size:
            c1, c2 = _sbx_and_poly_mut(pop[tourn()], pop[tourn()], rng)
            offspring.append(c1)
            if len(offspring) < pop_size:
                offspring.append(c2)
        offspring = np.asarray(offspring)
        off_objs = np.array([evaluate_individual(ind, p_nom, traj, design_scenarios, dt=dt) for ind in offspring])

        comb_pop = np.vstack([pop, offspring])
        comb_objs = np.vstack([objs, off_objs])
        comb_fronts = _fast_nondominated_sort(comb_objs)

        new_pop, new_objs = [], []
        for fr in comb_fronts:
            if len(new_pop) + len(fr) <= pop_size:
                for idx in fr:
                    new_pop.append(comb_pop[idx])
                    new_objs.append(comb_objs[idx])
            else:
                cd = _crowding_distance(comb_objs, fr)
                order = np.argsort(-cd)
                need = pop_size - len(new_pop)
                for k in range(need):
                    idx = fr[order[k]]
                    new_pop.append(comb_pop[idx])
                    new_objs.append(comb_objs[idx])
                break
        pop = np.asarray(new_pop)
        objs = np.asarray(new_objs)

    # Extraer frente de Pareto final y punto rodilla (distancia mínima al punto utópico normalizado)
    fronts = _fast_nondominated_sort(objs)
    pareto_idx = fronts[0]
    pf_objs = objs[pareto_idx]
    pf_pop = pop[pareto_idx]
    mins = pf_objs.min(axis=0)
    spans = np.maximum(pf_objs.max(axis=0) - mins, 1e-9)
    norm_pf = (pf_objs - mins) / spans
    knee_local = int(np.argmin(np.linalg.norm(norm_pf, axis=1)))
    best_x = pf_pop[knee_local]
    best_obj = pf_objs[knee_local]

    return {
        "seed": seed,
        "best_x": best_x.tolist(),
        "best_f1_rms_deg": float(best_obj[0]),
        "best_f2_thermal": float(best_obj[1]),
        "pareto_f1": pf_objs[:, 0].tolist(),
        "pareto_f2": pf_objs[:, 1].tolist(),
        "hist_f1": hist_best_f1,
        "hist_f2": hist_best_f2,
        "Kv_T_200Hz": float(np.max(best_x[6:9]) * 0.005),
        "Kv_T_100Hz": float(np.max(best_x[6:9]) * 0.01),
    }


def run_nsga2_multiseed(seeds=(101, 102, 103, 104, 105), pop_size: int = 18, n_gen: int = 16, out_json: Path | None = None) -> dict:
    runs = []
    for s in seeds:
        r = run_nsga2_single(s, pop_size=pop_size, n_gen=n_gen, dt=0.005)
        print(f"      NSGA-II semilla {s}: f1={r['best_f1_rms_deg']:.4f} deg, f2={r['best_f2_thermal']:.3f}, Kv*T(200Hz)={r['Kv_T_200Hz']:.3f}", flush=True)
        runs.append(r)
    f1s = np.array([r["best_f1_rms_deg"] for r in runs])
    f2s = np.array([r["best_f2_thermal"] for r in runs])
    # Seleccionar la corrida mediana/mejor en compromiso
    best_idx = int(np.argmin(f1s / np.mean(f1s) + f2s / np.mean(f2s)))
    winner = runs[best_idx]
    wx = np.asarray(winner["best_x"])
    summary = {
        "n_semillas": len(seeds),
        "semillas": list(seeds),
        "pop_size": pop_size,
        "n_gen": n_gen,
        "evaluaciones_por_corrida": pop_size * (n_gen + 1),
        "evaluaciones_totales": len(seeds) * pop_size * (n_gen + 1),
        "f1_rms_deg_media": round(float(np.mean(f1s)), 4),
        "f1_rms_deg_std": round(float(np.std(f1s, ddof=1)), 4),
        "f2_thermal_media": round(float(np.mean(f2s)), 4),
        "f2_thermal_std": round(float(np.std(f2s, ddof=1)), 4),
        "semilla_seleccionada": winner["seed"],
        "ganancias_optimas": {
            "Kp": [round(float(v), 2) for v in wx[0:3]],
            "Ki": [round(float(v), 2) for v in wx[3:6]],
            "Kv": [round(float(v), 2) for v in wx[6:9]],
        },
        "Kv_T_200Hz": round(winner["Kv_T_200Hz"], 3),
        "Kv_T_100Hz": round(winner["Kv_T_100Hz"], 3),
        "corridas": runs,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "results" / "nsga2_multiseed.json"
    res = run_nsga2_multiseed(out_json=out)
    print("NSGA-II Multi-Semilla OK:", {k: v for k, v in res.items() if k != "corridas"})
