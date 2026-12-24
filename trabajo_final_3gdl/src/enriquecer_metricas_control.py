# -*- coding: utf-8 -*-
"""
enriquecer_metricas_control.py — Calcula rigurosamente (sin re-ejecutar NSGA-II):
  1. Análisis dimensional y espectral discreto ZOH exacto para CTC-PID NSGA-II:
       - Ganancias en unidades correctas: Kp [s^-2], Ki [s^-3], Kv [s^-1]
       - Ganancia equivalente de par M_ii * Kp_i [N·m/rad]
       - Números adimensionales discretos: Kv*T, Kp*T^2, Ki*T^3
       - Condición Routh-Hurwitz continua: Kv*Kp > Ki
       - Radio espectral exacto de los polos discretos ZOH: max|z_i| < 1
  2. Porcentaje real de saturación (pct_sat) y ciclo de trabajo térmico máximo
     admisible D_max = (tau_cont / tau_RMS)^2 * 100% para los 10 controladores.
  3. Regenera las figuras actualizadas:
       - fig2_vision_6casos_antisobreajuste.png (con Baselines + Curva FAR/FRR 200 OOD)
       - fig3_softsensor_dbp.png (DBP vs MLP estático vs Diferenciador ruidoso)
       - fig4_nsga2_pareto_multiseed.png (eje Y limpio sin offset 2700-2850!)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dinamica_3gdl import ArmParams, Q_HOME, TEAM_STATIONS, make_pick_place_trajectory, mass_matrix
from controladores_10 import (
    CTCNSGA2Robusto,
    CTCNeuroPrecomp,
    PIDNoLinealLyapunov,
    get_12_uncertainty_sweep,
    get_8_scenarios,
    simulate_closed_loop,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.grid": True, "grid.alpha": 0.28,
})


def compute_exact_zoh_poles(kp: float, ki: float, kv: float, dt: float = 0.005) -> dict:
    """Calcula los polos discretos exactos ZOH del lazo de error CTC-PID:
       Planta linealizada: e_ddot = -u
       Controlador ZOH con integrador Euler: int_e(k+1) = int_e(k) + dt * e(k),
       u(k) = Kp*e(k) + Ki*int_e(k) + Kv*ed(k).
    """
    # Planta continua [e, ed] con entrada constante u(k) durante dt:
    # e(k+1)  = e(k) + dt*ed(k) - 0.5*dt^2 * u(k)
    # ed(k+1) = ed(k) - dt * u(k)
    # ie(k+1) = ie(k) + dt * e(k)
    A_cl = np.array([
        [1.0 - 0.5 * dt * dt * kp,  dt - 0.5 * dt * dt * kv, -0.5 * dt * dt * ki],
        [-dt * kp,                  1.0 - dt * kv,           -dt * ki],
        [dt,                        0.0,                      1.0],
    ], dtype=float)
    eigs = np.linalg.eigvals(A_cl)
    rho = float(np.max(np.abs(eigs)))
    return {
        "rho_zoh": round(rho, 4),
        "estable_zoh": bool(rho < 1.0),
        "Kv_T": round(kv * dt, 4),
        "Kp_T2": round(kp * dt * dt, 4),
        "Ki_T3": round(ki * dt**3, 6),
        "routh_ratio_KvKp_over_Ki": round((kv * kp) / max(ki, 1e-9), 1),
    }


def main():
    res_dir = ROOT / "results"
    fig_dir = res_dir / "figuras"
    ctrl = json.loads((res_dir / "resultados_control_10.json").read_text(encoding="utf-8"))
    nsga = json.loads((res_dir / "nsga2_multiseed.json").read_text(encoding="utf-8"))
    vis = json.loads((res_dir / "resultados_vision.json").read_text(encoding="utf-8"))
    ss = json.loads((res_dir / "resultados_softsensor.json").read_text(encoding="utf-8"))

    # 1) Análisis espectral discreto ZOH exacto y ganancias equivalentes de par
    p_nom = ArmParams()
    M_home = mass_matrix(p_nom, Q_HOME)
    g = nsga["ganancias_optimas"]
    zoh_axes = []
    for j in range(3):
        zp = compute_exact_zoh_poles(g["Kp"][j], g["Ki"][j], g["Kv"][j], dt=0.005)
        zp["eje"] = j + 1
        zp["M_ii_home_kgm2"] = round(float(M_home[j, j]), 6)
        zp["K_par_equiv_Nm_rad"] = round(float(M_home[j, j] * g["Kp"][j]), 2)
        zoh_axes.append(zp)

    # Enriquecer tabla de 10 controladores con pct_sat_150g, max_sat_8 y ciclo térmico admisible D_max [%]
    for row in ctrl["tabla_10_controladores"]:
        e150 = [e for e in row["escenarios"] if e["id"] == "E2_Carga_150g"][0]
        row["pct_sat_150g"] = e150["pct_sat"]
        row["max_sat_8_escenarios"] = round(max(float(e["pct_sat"]) for e in row["escenarios"]), 2)
        tr = float(row["thermal_150g"])
        row["duty_max_150g_pct"] = round(min(100.0, (1.0 / max(tr, 1e-6)) ** 2 * 100.0), 1)

    # Desglose exacto a 4 decimales de E1, E2, E3 para las 5 semillas NSGA-II
    traj = make_pick_place_trajectory(p_nom)
    design_scs = [sc for sc in get_8_scenarios(p_nom) if sc["in_sample"]]
    seeds_breakdown = []
    for run in nsga["corridas"]:
        x = np.asarray(run["best_x"], dtype=float)
        ct = CTCNSGA2Robusto(p_nom, Kp=x[0:3], Ki=x[3:6], Kv=x[6:9])
        vals = []
        for sc in design_scs:
            r = simulate_closed_loop(sc["plant"], ct, traj, T_total=1.95, dt=0.005, n_sub=4)
            vals.append({
                "id": sc["id"],
                "rms_deg": round(float(r["rms_deg"]), 4),
                "thermal_ratio": round(float(r["thermal_ratio"]), 4),
                "pct_sat": round(float(r["pct_sat"]), 2),
            })
        f1_m = round(float(np.mean([v["rms_deg"] for v in vals])), 4)
        f2_m = round(float(np.mean([v["thermal_ratio"] + 0.02 * v["pct_sat"] for v in vals])), 4)
        seeds_breakdown.append({
            "seed": int(run["seed"]),
            "E1_rms": vals[0]["rms_deg"], "E1_therm": vals[0]["thermal_ratio"],
            "E2_rms": vals[1]["rms_deg"], "E2_therm": vals[1]["thermal_ratio"],
            "E3_rms": vals[2]["rms_deg"], "E3_therm": vals[2]["thermal_ratio"],
            "f1_media": round(float(run["best_f1_rms_deg"]), 4),
            "f2_media": round(float(run["best_f2_thermal"]), 4),
            "f1_recalc": f1_m, "f2_recalc": f2_m,
        })

    # Auditoría exacta de saturación en los 12 barridos para los 3 controladores 8/8
    sweeps12 = get_12_uncertainty_sweep(p_nom)
    top3_objs = [
        ("2. PID no lineal (Lyapunov)", PIDNoLinealLyapunov(p_nom, Kp=22.0, Ki=1.8, Kv=0.28)),
        ("8. CTC + neuro-precomp", CTCNeuroPrecomp(p_nom)),
        ("10. CTC-PID NSGA-II robusto", CTCNSGA2Robusto(p_nom, Kp=g["Kp"], Ki=g["Ki"], Kv=g["Kv"])),
    ]
    sat_audit_top3 = {}
    for cname, obj in top3_objs:
        sats12 = []
        for sw in sweeps12:
            r = simulate_closed_loop(sw["plant"], obj, traj, T_total=1.95, dt=0.005, n_sub=5)
            sats12.append({"id": sw["id"], "pct_sat": round(float(r["pct_sat"]), 2)})
        row_c = [r for r in ctrl["tabla_10_controladores"] if r["nombre"] == cname][0]
        sat_audit_top3[cname] = {
            "max_sat_8_escenarios": row_c["max_sat_8_escenarios"],
            "escenarios_con_sat": [{"id": e["id"], "pct_sat": e["pct_sat"]} for e in row_c["escenarios"] if e["pct_sat"] > 0],
            "max_sat_12_barridos": round(max(x["pct_sat"] for x in sats12), 2),
            "n_barridos_con_sat": sum(1 for x in sats12 if x["pct_sat"] > 0),
        }

    # Autovalores exactos mínimos/máximos de M(q) en todo el espacio articular (0, 50, 150 g)
    eig_M_exact = []
    for load in (0.0, 0.050, 0.150):
        pl = p_nom.with_uncertainty(payload=load)
        lmin, lmax = 1e9, 0.0
        for q2 in np.linspace(pl.q_min[1], pl.q_max[1], 50):
            for q3 in np.linspace(pl.q_min[2], pl.q_max[2], 50):
                ev = np.linalg.eigvalsh(mass_matrix(pl, np.array([0.0, q2, q3])))
                lmin = min(lmin, float(ev[0])); lmax = max(lmax, float(ev[-1]))
        eig_M_exact.append({"carga_g": int(round(load * 1000)), "eig_min_M": round(lmin, 6), "eig_max_M": round(lmax, 6), "cota_I1": pl.I1})

    ctrl["analisis_discreto_zoh_nsga2"] = zoh_axes
    ctrl["nsga2_5_semillas_detalle"] = seeds_breakdown
    ctrl["auditoria_saturacion_top3"] = sat_audit_top3
    ctrl["autovalores_M_exactos"] = eig_M_exact
    (res_dir / "resultados_control_10.json").write_text(json.dumps(ctrl, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Análisis ZOH discreto NSGA-II:", zoh_axes)
    print("Auditoría saturación Top 3:", sat_audit_top3)
    c10 = ctrl["tabla_10_controladores"][9]
    print(f"CTC-NSGA2 150g -> pct_sat={c10['pct_sat_150g']}%, thermal_ratio={c10['thermal_150g']}, D_max={c10['duty_max_150g_pct']}%")

    # 2) Regenerar FIG 4 (NSGA-II) SIN offset científico en eje Y!
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    colors_s = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2"]
    for idx_r, run in enumerate(nsga["corridas"]):
        axes[0].scatter(run["pareto_f1"], run["pareto_f2"], s=32, alpha=0.82, color=colors_s[idx_r], label=f"Semilla {run['seed']}")
        axes[1].plot(run["hist_f1"], color=colors_s[idx_r], linewidth=1.6, label=f"Semilla {run['seed']}")
    win = [r for r in nsga["corridas"] if r["seed"] == nsga["semilla_seleccionada"]][0]
    axes[0].scatter([win["best_f1_rms_deg"]], [win["best_f2_thermal"]], s=140, marker="*", color="#dc2626", zorder=6, label="Solución Rodilla")
    axes[0].ticklabel_format(style="plain", useOffset=False, axis="both")
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    axes[0].set_title("(a) Frentes de Pareto NSGA-II (5 Semillas Independientes)")
    axes[0].set_xlabel("f₁: RMS angular medio [deg]")
    axes[0].set_ylabel("f₂: Razón térmica τ_RMS / τ_cont [adim.]")
    axes[0].legend(fontsize=7.5)

    rho_max = max(z["rho_zoh"] for z in zoh_axes)
    axes[1].set_title(f"(b) Convergencia Multi-Semilla (ρ_ZOH={rho_max:.3f}<1, Kv·T={nsga['Kv_T_200Hz']:.3f})")
    axes[1].set_xlabel("Generación")
    axes[1].set_ylabel("Mejor f₁ [deg]")
    axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_nsga2_pareto_multiseed.png", dpi=300)
    plt.close(fig)

    # 3) Regenerar FIG 3 (Soft Sensor DBP vs 3 Baselines + Varianza 5 trayectorias)
    ss_npz = np.load(res_dir / "softsensor_dbp.npz")
    b = ss["baselines_val_150g"]
    m5 = ss["resumen_5_trayectorias_no_vistas"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    axes[0].plot(ss_npz["t_va"], ss_npz["dq2_va"], "k-", linewidth=2.0, label="Velocidad real q̇₂ (150 g no vista)")
    axes[0].plot(ss_npz["t_va"], ss_npz["dq2_diff_va"], color="#f59e0b", alpha=0.50, linewidth=1.0, label=f"Dif. numérico ({b['diferenciador_numerico_ruidoso']['error_rel_pct']:.1f}%)")
    axes[0].plot(ss_npz["t_va"], ss_npz["dq2_stat_va"], color="#9333ea", linestyle=":", linewidth=1.3, label=f"MLP estático ({b['mlp_estatico_12n']['error_rel_pct']:.1f}%)")
    axes[0].plot(ss_npz["t_va"], ss_npz["dq2_obs_va"], color="#2563eb", linestyle="-.", linewidth=1.35, label=f"Obs. Luenberger nom. ({b['observador_luenberger_nominal']['error_rel_pct']:.1f}%)")
    axes[0].plot(ss_npz["t_va"], ss_npz["dq2_hat_va"], color="#16a34a", linestyle="--", linewidth=1.8, label=f"RNN-DBP ({b['rnn_dbp_recurrente_12n']['error_rel_pct']:.1f}%)")
    axes[0].set_title("(a) Estimación de q̇₂ en Trayectoria No Vista T1 (150 g + Ruido)")
    axes[0].set_xlabel("Tiempo [s]"); axes[0].set_ylabel("Velocidad articular q̇₂ [rad/s]")
    axes[0].legend(fontsize=7.2)

    names_b = ["Dif. num.\n(sin modelo)", "MLP estát.\n(12 neur.)", "Obs. Luenb.\n(mod. nom.)", "RNN-DBP\n(con ruido)", "RNN-DBP\n(limpia)"]
    keys_b = ["diferenciador_numerico_ruidoso", "mlp_estatico_12n", "observador_luenberger_nominal", "rnn_dbp_recurrente_12n", "rnn_dbp_limpio"]
    means_b = [m5[k]["media_pct"] for k in keys_b]
    stds_b = [m5[k]["std_pct"] for k in keys_b]
    cols_b = ["#f59e0b", "#9333ea", "#2563eb", "#16a34a", "#0d9488"]
    bars = axes[1].bar(names_b, means_b, yerr=stds_b, capsize=4, color=cols_b, width=0.56)
    axes[1].set_yscale("log")
    axes[1].set_ylim(2.0, 420.0)
    for bar, mv_b, sd_b in zip(bars, means_b, stds_b):
        axes[1].text(bar.get_x() + bar.get_width() / 2, (mv_b + sd_b) * 1.15, f"{mv_b:.1f}±{sd_b:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
    axes[1].set_ylabel("Error relativo medio ± std [%] (escala log)")
    axes[1].set_title("(b) Comparación en 5 Trayectorias No Vistas (40–150 g)")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_softsensor_dbp.png", dpi=300)
    plt.close(fig)

    # 4) Regenerar FIG 2 (Visión: 6 Casos + Baselines CV-5F + Curva FAR/FRR 200 OOD + Confusión)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), dpi=300)
    ax = axes[0, 0]
    styles = {
        "sigmoidea1_biasNO": ("#64748b", "--", "Sig1 sin Bias"),
        "sigmoidea1_biasSI": ("#2563eb", "-",  "Sig1 + Bias"),
        "sigmoidea2_biasNO": ("#f59e0b", "--", "Sig2 sin Bias"),
        "sigmoidea2_biasSI": ("#16a34a", "-",  "Sig2 + Bias (Unificado)"),
        "gaussiana_biasNO":  ("#ef4444", ":",  "Gauss sin Bias"),
        "gaussiana_biasSI":  ("#9333ea", "-.", "Gauss + Bias"),
    }
    for key, (col, ls, lab) in styles.items():
        jv = vis["curvas_6"][key]["J_val"]
        ax.plot(np.arange(len(jv)) * 5, jv, color=col, linestyle=ls, linewidth=1.6, label=lab)
    ax.set_title("(a) Costo en Validación No Vista (6 Casos de Clase)")
    ax.set_xlabel("Iteración"); ax.set_ylabel("J_val (MSE/2)")
    ax.legend(fontsize=7.5, loc="upper right")

    # (b) Comparación contra 4 líneas base en CV 5-Fold (con barras de error std)
    ax = axes[0, 1]
    bs = vis["baselines_cv_5fold"]
    b_labels = ["1-NN\nPCA24", "3-NN\nPCA24", "LDA reg.\nPCA24", "Logíst. L2\nPCA24", "MLP Prof.\n(Sig2+L2)"]
    b_means = [bs["1NN_PCA24"]["acc_media"], bs["3NN_PCA24"]["acc_media"], bs["LDA_reg_PCA24"]["acc_media"], bs["Logistica_L2_PCA24"]["acc_media"], vis["cv_5fold"]["acc_media"]]
    b_stds = [bs["1NN_PCA24"]["acc_std"], bs["3NN_PCA24"]["acc_std"], bs["LDA_reg_PCA24"]["acc_std"], bs["Logistica_L2_PCA24"]["acc_std"], vis["cv_5fold"]["acc_std"]]
    b_cols = ["#94a3b8", "#64748b", "#3b82f6", "#0d9488", "#16a34a"]
    bars = ax.bar(b_labels, b_means, yerr=b_stds, capsize=4, color=b_cols, width=0.58)
    for bar, m in zip(bars, b_means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 1.5, f"{m:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_ylim(0, 110); ax.set_ylabel("Exactitud CV 5-Fold [%]")
    ax.set_title("(b) MLP vs 4 Líneas Base Clásicas (Mismos Folds, 0 Fuga)")

    # (c) Curva FAR / FRR estrictamente Out-of-Fold (200 patrones OOD)
    ax = axes[1, 0]
    ff = vis["curva_far_frr_oof"]
    ax.plot(ff["umbrales"], ff["far_pct"], "r-o", linewidth=1.7, markersize=4, label="FAR (200 patrones OOD)")
    ax.plot(ff["umbrales"], ff["frr_pct"], "b-s", linewidth=1.7, markersize=4, label="FRR (50 rostros OOF)")
    ax.axvline(vis["umbral_rechazo"], color="#16a34a", linestyle="--", linewidth=1.4, label=f"Umbral OOF = {vis['umbral_rechazo']:.2f}")
    ax.set_title("(c) Curva FAR / FRR Out-of-Fold (Calibración Sin Fuga)")
    ax.set_xlabel("Umbral de confianza"); ax.set_ylabel("Tasa de error [%]"); ax.set_ylim(-3, 105)
    ax.legend(fontsize=7.8)

    # (d) Matriz de Confusión 5-Fold CV
    ax = axes[1, 1]
    cm = np.array(vis["cv_5fold"]["matriz_confusion_50"])
    classes = ["Amit", "Franklin", "Jose Luis", "Raquel", "Yasmin"]
    im_cm = ax.imshow(cm, cmap="Blues", vmin=0, vmax=10)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] >= 6 else "#1e293b", fontweight="bold")
    ax.set_xticks(range(5)); ax.set_xticklabels(classes, rotation=25, fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
    ci = vis["cv_5fold"]["ci95_wilson"]
    ax.set_title(f"(d) Confusión CV 5-Fold ({vis['cv_5fold']['acc_media']:.1f}%, IC95% [{ci[0]:.1f}%, {ci[1]:.1f}%])")
    fig.colorbar(im_cm, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_vision_6casos_antisobreajuste.png", dpi=300)
    plt.close(fig)

    # 5) Regenerar FIG 8 con título honesto ("Modelo Digital de Simulación 3D en MuJoCo", sin sobreafirmar gemelo validado en hardware)
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "brazo_3d_exacto.xml"))
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.05, 0.0, 0.11]
    cam.distance = 0.56; cam.azimuth = 128; cam.elevation = -22
    renderer = mujoco.Renderer(model, height=540, width=720)
    poses = [
        ("Home (Espera de rostro)", Q_HOME, TEAM_STATIONS["Amit"]),
        ("Estación Amit (Reconocido)", make_pick_place_trajectory(p_nom, TEAM_STATIONS["Amit"]).wp[-1], TEAM_STATIONS["Amit"]),
        ("Estación Raquel (Reconocida)", make_pick_place_trajectory(p_nom, TEAM_STATIONS["Raquel"]).wp[-1], TEAM_STATIONS["Raquel"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), dpi=300)
    for ax, (title, q_pose, tgt) in zip(axes, poses):
        data.qpos[:3] = q_pose
        data.mocap_pos[0] = tgt
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        ax.imshow(renderer.render())
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Modelo Digital de Simulación 3D en MuJoCo (Verificación de Software — brazo_3d_exacto.xml, Conejo Benítez 2021)", fontsize=10.3, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "fig8_gemelo_mujoco_3d.png", dpi=300)
    plt.close(fig)
    print("Figuras 2, 3, 4 y 8 actualizadas exitosamente.")


if __name__ == "__main__":
    main()
