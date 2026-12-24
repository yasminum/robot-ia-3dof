# -*- coding: utf-8 -*-
"""
red_dinamica_softsensor.py — Red Neuronal Dinámica / Recurrente (Sesión 14:
Dynamic Backpropagation — Softsensor2.m) con comparación rigurosa frente a
dos líneas base (Diferenciador numérico sobre encoder AX-12A y MLP estático).

Formulación fiel a Softsensor2.m sin prefiltrado con desfase:
  - El propio estado recurrente x(k) = y_hat(k-1) actúa como filtro dinámico
    no lineal fusionando [x_rec(k-1), Δq2(k), q2(k), τ2(k), bias=1].
  - Ruido realista de cuantización/medición de encoder Dynamixel AX-12A
    (sigma_q = 0.0005 rad) en entrenamiento y validación no vista (120 g y 150 g).
  - Comparación directa: Diferenciador numérico vs MLP estático vs RNN-DBP.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from dinamica_3gdl import ArmParams, QuinticTrajectory, ik
from controladores_10 import CTCClasico, simulate_closed_loop


class SoftSensorDBP:
    """Red Neuronal Recurrente con Dynamic Backpropagation (exacto a Softsensor2.m)."""

    def __init__(self, n_hidden: int = 12, eta: float = 0.55, etac: float = 0.08, etaa: float = 0.08, seed: int = 42):
        self.ne = 5  # [x_rec, dq_raw, q2, tau2, bias]
        self.nm = int(n_hidden)
        self.ns = 1
        self.eta = float(eta)
        self.etac = float(etac)
        self.etaa = float(etaa)
        rng = np.random.default_rng(seed)
        self.v = 0.12 * rng.standard_normal((self.ne, self.nm))
        self.w = 0.12 * rng.standard_normal((self.nm, self.ns))
        self.c = np.zeros(self.nm, dtype=float)
        self.a = np.ones(self.nm, dtype=float)
        self.scales = {}
        self.hist_errel = []

    @staticmethod
    def _raw_delta_q(q: np.ndarray) -> np.ndarray:
        dq = np.zeros_like(q)
        dq[1:] = q[1:] - q[:-1]
        return dq

    def predict_sequence(self, q2: np.ndarray, tau2: np.ndarray, y0: float = 0.0) -> np.ndarray:
        dq_i = self._raw_delta_q(q2) / self.scales["kdq"]
        qn = q2 / self.scales["kq"]
        tn = tau2 / self.scales["kt"]
        ndata = len(q2)
        y_hat = np.zeros(ndata, dtype=float)
        x = float(y0 / self.scales["kv"])
        y_hat[0] = x
        a_safe = np.maximum(self.a, 0.25)
        for k in range(ndata - 1):
            in_red = np.array([x, dq_i[k + 1], qn[k], tn[k], 1.0], dtype=float)
            m = self.v.T @ in_red
            arg = np.clip(-(m - self.c) / a_safe, -20.0, 20.0)
            n = 2.0 / (1.0 + np.exp(arg)) - 1.0
            out = float((self.w.T @ n)[0])
            y_hat[k + 1] = out
            x = float(np.clip(out, -2.5, 2.5))
        return y_hat * self.scales["kv"]

    def fit(self, seqs_q2: list[np.ndarray], seqs_tau2: list[np.ndarray], seqs_dq2: list[np.ndarray], max_epochs: int = 500, errormax_pct: float = 1.5) -> dict:
        all_q = np.concatenate(seqs_q2)
        all_dq = np.concatenate([self._raw_delta_q(q) for q in seqs_q2])
        all_t = np.concatenate(seqs_tau2)
        all_v = np.concatenate(seqs_dq2)

        self.scales = {
            "kq": float(max(np.max(np.abs(all_q)), 1e-6)),
            "kdq": float(max(np.max(np.abs(all_dq)), 1e-6)),
            "kt": float(max(np.max(np.abs(all_t)), 1e-6)),
            "kv": float(max(np.max(np.abs(all_v)), 1e-6)),
        }

        norm_seqs = []
        outsum2 = 0.0
        total_steps = 0
        for q, tau, vel in zip(seqs_q2, seqs_tau2, seqs_dq2):
            dq_i = self._raw_delta_q(q) / self.scales["kdq"]
            qn = q / self.scales["kq"]
            tn = tau / self.scales["kt"]
            vn = vel / self.scales["kv"]
            norm_seqs.append((dq_i, qn, tn, vn))
            outsum2 += float(np.sum(vn[1:] ** 2))
            total_steps += len(vn) - 1

        self.hist_errel = []
        best_err = float("inf")
        best_params = (self.v.copy(), self.w.copy(), self.c.copy(), self.a.copy())
        # Momento ligero para acelerar convergencia DBP sin perder fidelidad a Softsensor2.m
        mw = np.zeros_like(self.w); mv = np.zeros_like(self.v)

        for _ep in range(1, max_epochs + 1):
            dJdw_t = np.zeros_like(self.w)
            dJdv_t = np.zeros_like(self.v)
            dJdc_t = np.zeros_like(self.c)
            dJda_t = np.zeros_like(self.a)
            ersum2 = 0.0
            a_safe = np.maximum(self.a, 0.25)

            for dq_i, qn, tn, vn in norm_seqs:
                dy1dw_t = np.zeros((self.nm, 1), dtype=float)
                dy1dv_t = np.zeros((self.ne, self.nm), dtype=float)
                dy1dc_t = np.zeros(self.nm, dtype=float)
                dy1da_t = np.zeros(self.nm, dtype=float)
                x = float(vn[0])

                for k in range(len(vn) - 1):
                    in_red = np.array([x, dq_i[k + 1], qn[k], tn[k], 1.0], dtype=float)
                    m = self.v.T @ in_red
                    arg = np.clip(-(m - self.c) / a_safe, -20.0, 20.0)
                    n = 2.0 / (1.0 + np.exp(arg)) - 1.0
                    out_red = float((self.w.T @ n)[0])

                    dndm = (1.0 - n * n) / (2.0 * a_safe)
                    w1 = self.w[:, 0]
                    dy1dw_s = n.reshape(-1, 1)
                    dy1dv_s = np.outer(in_red, w1 * dndm)
                    dy1dc_s = w1 * ((n * n - 1.0) / (2.0 * a_safe))
                    dy1da_s = w1 * ((n * n - 1.0) * (m - self.c) / (2.0 * a_safe * a_safe))

                    jacob = float(np.clip(np.dot(w1 * dndm, self.v[0, :]), -0.88, 0.88))
                    dy1dw_t = dy1dw_s + jacob * dy1dw_t
                    dy1dv_t = dy1dv_s + jacob * dy1dv_t
                    dy1dc_t = dy1dc_s + jacob * dy1dc_t
                    dy1da_t = dy1da_s + jacob * dy1da_t

                    er = out_red - vn[k + 1]
                    dJdw_t += er * dy1dw_t
                    dJdv_t += er * dy1dv_t
                    dJdc_t += er * dy1dc_t
                    dJda_t += er * dy1da_t
                    ersum2 += er * er
                    x = float(np.clip(out_red, -2.5, 2.5))

            gw = np.clip(dJdw_t / total_steps + 1e-4 * self.w, -1.0, 1.0)
            gv = np.clip(dJdv_t / total_steps + 1e-4 * self.v, -1.0, 1.0)
            mw = 0.65 * mw + self.eta * gw
            mv = 0.65 * mv + self.eta * gv
            self.w -= mw
            self.v -= mv
            self.c -= self.etac * np.clip(dJdc_t / total_steps, -1.0, 1.0)
            self.a = np.clip(self.a - self.etaa * np.clip(dJda_t / total_steps, -1.0, 1.0), 0.25, 4.0)

            errel = 100.0 * float(np.sqrt(ersum2 / max(outsum2, 1e-12)))
            self.hist_errel.append(errel)
            if errel < best_err:
                best_err = errel
                best_params = (self.v.copy(), self.w.copy(), self.c.copy(), self.a.copy())
            if errel <= errormax_pct:
                break

        self.v, self.w, self.c, self.a = best_params
        return {"epocas": len(self.hist_errel), "error_rel_train_pct": round(best_err, 2)}


def _fit_static_mlp_baseline(seqs_q2, seqs_tau2, seqs_dq2, scales, seed=42):
    """Línea base 2: MLP estático (12 neuronas ocultas, SIN estado recurrente)."""
    X_list, y_list = [], []
    for q, tau, vel in zip(seqs_q2, seqs_tau2, seqs_dq2):
        dq_i = SoftSensorDBP._raw_delta_q(q) / scales["kdq"]
        qn, tn, vn = q / scales["kq"], tau / scales["kt"], vel / scales["kv"]
        for k in range(len(vn) - 1):
            X_list.append([dq_i[k + 1], qn[k], tn[k], 1.0])
            y_list.append([vn[k + 1]])
    X = np.asarray(X_list, dtype=float)
    Y = np.asarray(y_list, dtype=float)
    rng = np.random.default_rng(seed)
    v = 0.15 * rng.standard_normal((4, 12))
    w = 0.15 * rng.standard_normal((12, 1))
    nx = len(X)
    for _ in range(500):
        n = 2.0 / (1.0 + np.exp(-np.clip(X @ v, -20, 20))) - 1.0
        er = n @ w - Y
        dndm = 0.5 * (1.0 - n * n)
        w -= 0.45 * ((n.T @ er) / nx + 1e-4 * w)
        v -= 0.45 * ((X.T @ ((er @ w.T) * dndm)) / nx + 1e-4 * v)

    def predict(q2, tau2):
        dq_i = SoftSensorDBP._raw_delta_q(q2) / scales["kdq"]
        qn, tn = q2 / scales["kq"], tau2 / scales["kt"]
        out_seq = np.zeros(len(q2))
        for k in range(len(q2) - 1):
            inp = np.array([dq_i[k + 1], qn[k], tn[k], 1.0])
            n = 2.0 / (1.0 + np.exp(-np.clip(inp @ v, -20, 20))) - 1.0
            out_seq[k + 1] = float((n @ w)[0]) * scales["kv"]
        return out_seq

    return predict


def _diff_raw_baseline(q2_noisy: np.ndarray, dt: float = 0.01) -> np.ndarray:
    """Línea base 1: Diferenciador numérico causal (q[k]-q[k-1])/dt sobre encoder ruidoso."""
    raw = np.zeros_like(q2_noisy)
    raw[1:] = (q2_noisy[1:] - q2_noisy[:-1]) / dt
    return raw


def _analytical_observer_baseline(
    p_nom: ArmParams,
    q_noisy_3: np.ndarray,
    tau_3: np.ndarray,
    v0_3: np.ndarray,
    dt: float = 0.01,
    L1: float = 28.0,
    L2: float = 220.0,
) -> np.ndarray:
    """Línea base 3: Observador dinámico analítico de Luenberger de alta ganancia
    usando el modelo nominal (0 g, desconociendo la carga real) con innovación de encoder:
      q_hat_dot = v_hat + L1*(q_meas - q_hat)
      v_hat_dot = M_nom(q_hat)^-1 * (tau - C_nom*v_hat - g_nom - Fv*v_hat) + L2*(q_meas - q_hat)
    """
    from dinamica_3gdl import forward_dynamics

    N = len(q_noisy_3)
    qh = q_noisy_3[0].copy()
    vh = v0_3.copy()
    v2_hat = np.zeros(N, dtype=float)
    v2_hat[0] = vh[1]
    sub = 4
    h = dt / sub
    for k in range(N - 1):
        qm = q_noisy_3[k + 1]
        tk = tau_3[k]
        for _ in range(sub):
            innov = qm - qh
            ddq_nom = forward_dynamics(p_nom, qh, vh, tk)
            qh = qh + h * (vh + L1 * innov)
            vh = vh + h * (ddq_nom + L2 * innov)
        v2_hat[k + 1] = vh[1]
    return v2_hat


def run_softsensor_experiment(out_dir: str | Path) -> dict:
    p_nom = ArmParams()
    ctrl = CTCClasico(p_nom)
    rng = np.random.default_rng(2026)
    sigma_enc = 0.0005  # ruido realista de encoder (~0.029 deg)

    q0 = np.array([0.0, 0.55, -0.70])
    q1 = ik(p_nom, np.array([0.17, 0.08, 0.16]), elbow=-1)
    q2 = ik(p_nom, np.array([0.14, -0.10, 0.11]), elbow=-1)
    q3 = ik(p_nom, np.array([0.16, 0.05, 0.19]), elbow=-1)
    traj_tr = QuinticTrajectory([q0, q1, q2, q3], [0.0, 0.7, 1.4, 2.0])

    tr_sims = [
        simulate_closed_loop(p_nom.with_uncertainty(payload=pay), ctrl, traj_tr, T_total=2.0, dt=0.01, n_sub=5)
        for pay in (0.0, 0.075, 0.150)
    ]
    tr_q = [s["q"][:, 1] + rng.normal(0.0, sigma_enc, len(s["t"])) for s in tr_sims]
    tr_t = [s["tau"][:, 1] for s in tr_sims]
    tr_v = [s["dq"][:, 1] for s in tr_sims]

    # 5 trayectorias COMPLETAMENTE NO VISTAS (distintos waypoints, duraciones y cargas 40–150 g)
    unseen_specs = [
        ("T1_150g", 0.150, [q0, ik(p_nom, np.array([-0.08, 0.17, 0.16]), -1), ik(p_nom, np.array([0.12, -0.14, 0.14]), -1)], [0.0, 0.90, 1.80], 1.80),
        ("T2_120g", 0.120, [q0, ik(p_nom, np.array([0.18, 0.02, 0.10]), -1), ik(p_nom, np.array([0.05, 0.18, 0.21]), -1)], [0.0, 0.85, 1.70], 1.70),
        ("T3_100g", 0.100, [q0, ik(p_nom, np.array([0.13, 0.13, 0.12]), -1), ik(p_nom, np.array([0.15, -0.11, 0.19]), -1)], [0.0, 0.80, 1.65], 1.65),
        ("T4_80g",  0.080, [q0, ik(p_nom, np.array([0.10, -0.16, 0.18]), -1), ik(p_nom, np.array([0.18, 0.06, 0.12]), -1)], [0.0, 0.95, 1.85], 1.85),
        ("T5_40g",  0.040, [q0, ik(p_nom, np.array([0.16, -0.05, 0.20]), -1), ik(p_nom, np.array([-0.06, 0.17, 0.13]), -1)], [0.0, 0.75, 1.60], 1.60),
    ]
    unseen_sims = []
    for tid, pay, wps, tts, Ttot in unseen_specs:
        trj = QuinticTrajectory(wps, tts)
        sim = simulate_closed_loop(p_nom.with_uncertainty(payload=pay), ctrl, trj, T_total=Ttot, dt=0.01, n_sub=5)
        q_noisy_3 = sim["q"] + rng.normal(0.0, sigma_enc, sim["q"].shape)
        unseen_sims.append((tid, pay, sim, q_noisy_3))

    def eval_pred(yh, y_true):
        rmse = float(np.sqrt(np.mean((yh - y_true) ** 2)))
        errel = 100.0 * float(np.linalg.norm(yh - y_true) / max(np.linalg.norm(y_true), 1e-9))
        return round(rmse, 4), round(errel, 2)

    # Entrenar 3 semillas independientes para reportar repetibilidad (semilla 42 como referencia)
    seed_models = {}
    seed_T1_errs = []
    for sd in (42, 102, 202):
        m = SoftSensorDBP(n_hidden=12, eta=0.55, etac=0.08, etaa=0.08, seed=sd)
        fres = m.fit(tr_q, tr_t, tr_v, max_epochs=450, errormax_pct=1.8)
        seed_models[sd] = (m, fres)
        _, e1 = eval_pred(m.predict_sequence(unseen_sims[0][3][:, 1], unseen_sims[0][2]["tau"][:, 1], unseen_sims[0][2]["dq"][0, 1]), unseen_sims[0][2]["dq"][:, 1])
        seed_T1_errs.append(e1)

    ss, fit_res = seed_models[42]
    static_pred = _fit_static_mlp_baseline(tr_q, tr_t, tr_v, ss.scales, seed=42)

    # Evaluar los 4 estimadores en las 5 trayectorias no vistas
    per_traj = []
    for tid, pay, sim, q_noisy_3 in unseen_sims:
        q2n = q_noisy_3[:, 1]
        t2 = sim["tau"][:, 1]
        v2_true = sim["dq"][:, 1]

        yh_dbp = ss.predict_sequence(q2n, t2, v2_true[0])
        yh_stat = static_pred(q2n, t2)
        yh_diff = _diff_raw_baseline(q2n, dt=0.01)
        yh_obs = _analytical_observer_baseline(p_nom, q_noisy_3, sim["tau"], sim["dq"][0], dt=0.01)
        yh_clean = ss.predict_sequence(sim["q"][:, 1], t2, v2_true[0])

        r_dbp, e_dbp = eval_pred(yh_dbp, v2_true)
        r_stat, e_stat = eval_pred(yh_stat, v2_true)
        r_diff, e_diff = eval_pred(yh_diff, v2_true)
        r_obs, e_obs = eval_pred(yh_obs, v2_true)
        _, e_cln = eval_pred(yh_clean, v2_true)
        per_traj.append({
            "id": tid, "carga_g": int(round(pay * 1000)),
            "diff_err_pct": e_diff, "diff_rmse": r_diff,
            "mlp_err_pct": e_stat, "mlp_rmse": r_stat,
            "obs_err_pct": e_obs, "obs_rmse": r_obs,
            "dbp_err_pct": e_dbp, "dbp_rmse": r_dbp,
            "dbp_clean_err_pct": e_cln,
        })
        if tid == "T1_150g":
            sim_va150 = sim
            q_va150_noisy = q2n
            yh_dbp_150, yh_stat_150, yh_diff_150, yh_obs_150 = yh_dbp, yh_stat, yh_diff, yh_obs

    def _agg(key):
        arr = np.array([r[key] for r in per_traj], dtype=float)
        return {
            "media_pct": round(float(np.mean(arr)), 2),
            "std_pct": round(float(np.std(arr, ddof=1)), 2),
            "peor_caso_pct": round(float(np.max(arr)), 2),
            "mejor_caso_pct": round(float(np.min(arr)), 2),
        }

    t1 = per_traj[0]
    t2 = per_traj[1]
    yh_tr0 = ss.predict_sequence(tr_q[0], tr_t[0], tr_v[0][0])
    rmse_tr, _ = eval_pred(yh_tr0, tr_v[0])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "softsensor_dbp.npz",
        t_tr=tr_sims[0]["t"], dq2_tr=tr_v[0], dq2_hat_tr=yh_tr0,
        t_va=sim_va150["t"], dq2_va=sim_va150["dq"][:, 1],
        dq2_hat_va=yh_dbp_150, dq2_stat_va=yh_stat_150,
        dq2_diff_va=yh_diff_150, dq2_obs_va=yh_obs_150,
        hist_errel=np.asarray(ss.hist_errel),
        v=ss.v, w=ss.w, c=ss.c, a=ss.a,
    )
    mat_d = out.parent / "data" / "datos_matlab"
    mat_d.mkdir(parents=True, exist_ok=True)
    np.savetxt(mat_d / "softsensor_train.csv", np.column_stack([tr_sims[0]["t"], tr_q[0], tr_t[0], tr_v[0]]), delimiter=",", fmt="%.6f")
    np.savetxt(mat_d / "softsensor_val_150g.csv", np.column_stack([sim_va150["t"], q_va150_noisy, sim_va150["tau"][:, 1], sim_va150["dq"][:, 1]]), delimiter=",", fmt="%.6f")

    summary = {
        **fit_res,
        "sigma_encoder_rad": sigma_enc,
        "rmse_train_rads": rmse_tr,
        "rmse_val_150g_rads": t1["dbp_rmse"],
        "error_rel_val_150g_pct": t1["dbp_err_pct"],
        "error_rel_val_150g_limpio_pct": t1["dbp_clean_err_pct"],
        "error_rel_val_120g_pct": t2["dbp_err_pct"],
        "semillas_dbp_T1_150g": {
            "semillas": [42, 102, 202],
            "errores_pct": seed_T1_errs,
            "media_pct": round(float(np.mean(seed_T1_errs)), 2),
            "std_pct": round(float(np.std(seed_T1_errs, ddof=1)), 2),
        },
        "baselines_val_150g": {
            "diferenciador_numerico_ruidoso": {"rmse_rads": t1["diff_rmse"], "error_rel_pct": t1["diff_err_pct"]},
            "mlp_estatico_12n": {"rmse_rads": t1["mlp_rmse"], "error_rel_pct": t1["mlp_err_pct"]},
            "observador_luenberger_nominal": {"rmse_rads": t1["obs_rmse"], "error_rel_pct": t1["obs_err_pct"]},
            "rnn_dbp_recurrente_12n": {"rmse_rads": t1["dbp_rmse"], "error_rel_pct": t1["dbp_err_pct"]},
        },
        "resumen_5_trayectorias_no_vistas": {
            "n_trayectorias": len(per_traj),
            "diferenciador_numerico_ruidoso": _agg("diff_err_pct"),
            "mlp_estatico_12n": _agg("mlp_err_pct"),
            "observador_luenberger_nominal": _agg("obs_err_pct"),
            "rnn_dbp_recurrente_12n": _agg("dbp_err_pct"),
            "rnn_dbp_limpio": _agg("dbp_clean_err_pct"),
            "detalle_por_trayectoria": per_traj,
        },
        "arquitectura": "RNN-DBP 5(x_rec, dq2, q2, tau2, bias)-12-1 (Sigmoidea 2 adaptable a, c)",
    }
    (out / "resultados_softsensor.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    print(json.dumps(run_softsensor_experiment(base / "results"), indent=2, ensure_ascii=False))
