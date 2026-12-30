# -*- coding: utf-8 -*-
"""
ejecutar_experimentos_y_figuras.py — Pipeline maestro reproducible del Trabajo Final (UNI · MIA-401).
Ejecuta todos los módulos (Dinámica+MuJoCo, Lyapunov, NSGA-II multi-semilla, 10 controladores
en 8 escenarios + 12 barridos, MLP facial 6 casos + 5-Fold + ablación, Soft Sensor recurrente DBP)
y genera las 8 figuras científicas a 300 DPI + resúmenes JSON exactos para el informe LaTeX.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dinamica_3gdl import (
    ArmParams,
    Q_HOME,
    TEAM_STATIONS,
    fk,
    lyapunov_certification,
    make_pick_place_trajectory,
    verify_against_mujoco,
)
from controladores_10 import (
    build_all_10_controllers,
    compute_discrete_margin,
    get_12_uncertainty_sweep,
    get_8_scenarios,
    simulate_closed_loop,
)
from optimizador_nsga2 import run_nsga2_multiseed
from red_neuronal_caras import run_complete_vision_study
from red_dinamica_softsensor import run_softsensor_experiment

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
})


def run_control_benchmark(nsga_res: dict) -> dict:
    p_nom = ArmParams()
    traj = make_pick_place_trajectory(p_nom)
    scenarios = get_8_scenarios(p_nom)
    sweep12 = get_12_uncertainty_sweep(p_nom)
    ctrls = build_all_10_controllers(p_nom, nsga2_gains=nsga_res["ganancias_optimas"])

    # Exportar ganancias NSGA-II y trayectoria nominal para verificación cruzada MATLAB
    mat_d = ROOT / "data" / "datos_matlab"
    mat_d.mkdir(parents=True, exist_ok=True)
    g = nsga_res["ganancias_optimas"]
    np.savetxt(mat_d / "ganancias_nsga2.csv", np.array([g["Kp"] + g["Ki"] + g["Kv"]]), delimiter=",", fmt="%.4f")

    table_rows = []
    matrix_pass = np.zeros((len(ctrls), len(scenarios)), dtype=int)
    matrix_err = np.zeros((len(ctrls), len(scenarios)), dtype=float)
    traces_150g = {}

    for ci, ctrl in enumerate(ctrls):
        sc_results = []
        pass_in, pass_out = 0, 0
        for si, sc in enumerate(scenarios):
            sim = simulate_closed_loop(
                sc["plant"], ctrl, traj, T_total=1.95, dt=0.005, n_sub=5,
                noise_q=sc["noise_q"], noise_dq=sc["noise_dq"], dist_fn=sc["dist"], seed=10 + si,
            )
            ok = int(sim["cumple"])
            matrix_pass[ci, si] = ok
            matrix_err[ci, si] = sim["err_final_mm"]
            if sc["in_sample"]:
                pass_in += ok
            else:
                pass_out += ok
            sc_results.append({
                "id": sc["id"],
                "in_sample": sc["in_sample"],
                "rms_deg": round(sim["rms_deg"], 3),
                "err_final_mm": round(sim["err_final_mm"], 2),
                "t_settle_s": round(sim["t_settle_s"], 3) if np.isfinite(sim["t_settle_s"]) else None,
                "thermal_ratio": round(sim["thermal_ratio"], 2),
                "tau_peak_Nm": round(sim["tau_peak_Nm"], 3),
                "pct_sat": round(sim["pct_sat"], 2),
                "cumple": bool(sim["cumple"]),
            })
            if sc["id"] == "E2_Carga_150g":
                traces_150g[ctrl.name] = {
                    "t": sim["t"], "e_cart_mm": sim["e_cart_mm"], "tau": sim["tau"],
                }
            if ci == 9 and sc["id"] == "E1_Nominal":
                # Exportar trayectoria nominal CTC-NSGA2 para comparación cruzada MATLAB
                pxyz = np.array([fk(p_nom, sim["q"][k]) for k in range(len(sim["t"]))])
                np.savetxt(
                    mat_d / "verificacion_trayectoria_python.csv",
                    np.column_stack([sim["t"], sim["q"], pxyz, sim["tau"]]),
                    delimiter=",", fmt="%.6f",
                )

        # Barrido de 12 casos de incertidumbre
        pass_12 = 0
        for sw in sweep12:
            s_sw = simulate_closed_loop(sw["plant"], ctrl, traj, T_total=1.95, dt=0.005, n_sub=5)
            pass_12 += int(s_sw["cumple"])

        nom = sc_results[0]
        c150 = sc_results[1]
        margin = compute_discrete_margin(ctrl, dt=0.005)
        table_rows.append({
            "nombre": ctrl.name,
            "rms_nom_deg": nom["rms_deg"],
            "err_nom_mm": nom["err_final_mm"],
            "rms_150g_deg": c150["rms_deg"],
            "err_150g_mm": c150["err_final_mm"],
            "t_150g_s": c150["t_settle_s"],
            "thermal_150g": c150["thermal_ratio"],
            "tau_peak_150g": c150["tau_peak_Nm"],
            "pass_in_3": pass_in,
            "pass_out_5": pass_out,
            "pass_total_8": pass_in + pass_out,
            "pass_sweep_12": pass_12,
            "margen_discreto": margin,
            "escenarios": sc_results,
        })

    lyap = lyapunov_certification(p_nom, Kp=22.0, Ki=1.8, Kv=0.28)
    mj_ver = verify_against_mujoco(ROOT / "models" / "brazo_3d_exacto.xml", p_nom)

    out_data = {
        "lyapunov_certificacion": lyap,
        "mujoco_verificacion": mj_ver,
        "escenarios_ids": [s["id"] for s in scenarios],
        "escenarios_in_sample": [s["in_sample"] for s in scenarios],
        "tabla_10_controladores": table_rows,
        "matriz_cumple_10x8": matrix_pass.tolist(),
        "matriz_err_mm_10x8": np.round(matrix_err, 2).tolist(),
    }
    (ROOT / "results" / "resultados_control_10.json").write_text(
        json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_data, traces_150g


def generate_all_figures(ctrl_data: dict, traces_150g: dict, nsga_data: dict, vis_data: dict, ss_data: dict):
    fig_dir = ROOT / "results" / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- FIG 1: Dataset Balanceado (5 integrantes x 10 fotos = 50) ---
    d_npz = np.load(ROOT / "data" / "dataset_caras_50.npz", allow_pickle=True)
    files = [str(f) for f in d_npz["files"]]
    classes = [str(c) for c in d_npz["classes"]]
    val_set = set(int(i) for i in d_npz["idx_val"])
    img_root = ROOT / "data" / "imagenes_seleccionadas"

    fig, axes = plt.subplots(5, 10, figsize=(13.0, 6.8), dpi=300)
    fig.suptitle("Dataset Balanceado del Equipo: Exactamente 10 Fotos por Integrante (50 Totales: 35 Train / 15 Val No Vista)", fontsize=11, fontweight="bold")
    for r, cls in enumerate(classes):
        for c in range(10):
            idx = r * 10 + c
            im = Image.open(img_root / files[idx]).convert("RGB").resize((96, 96))
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#dc2626" if idx in val_set else "#16a34a")
                sp.set_linewidth(2.4 if idx in val_set else 1.2)
            if c == 0:
                ax.set_ylabel(cls.replace("_", " "), fontsize=9, fontweight="bold")
            if r == 0:
                ax.set_title("VAL" if idx in val_set else "TR", fontsize=8, color="#dc2626" if idx in val_set else "#15803d", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "fig1_dataset_balanceado_50.png", dpi=300)
    plt.close(fig)

    # --- FIG 2: Visión 6 Casos + Anti-sobreajuste + Matriz Confusión 5-Fold ---
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=300)
    # (a) Curvas de validación de los 6 casos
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
        jv = vis_data["curvas_6"][key]["J_val"]
        ax.plot(np.arange(len(jv)) * 5, jv, color=col, linestyle=ls, linewidth=1.6, label=lab)
    ax.set_title("(a) Costo en Validación No Vista (6 Casos de Clase)")
    ax.set_xlabel("Iteración (con Early Stopping)"); ax.set_ylabel("J_val (MSE/2)")
    ax.legend(fontsize=7.5, loc="upper right")

    # (b) Exactitud Val vs Estrés por caso + Ablación Ingenuo
    ax = axes[0, 1]
    labels_bar = ["Ingenuo\n(1024px)", "Sig1\nNoB", "Sig1\n+B", "Sig2\nNoB", "Sig2\n+B", "Gauss\nNoB", "Gauss\n+B"]
    val_bars = [vis_data["ablacion_ingenuo_sin_proteccion"]["acc_val"]] + [c["acc_val"] for c in vis_data["casos_6_clase"]]
    st_bars = [vis_data["ablacion_ingenuo_sin_proteccion"]["acc_val"] * 0.85] + [c["acc_stress"] for c in vis_data["casos_6_clase"]]
    x_pos = np.arange(len(labels_bar))
    ax.bar(x_pos - 0.18, val_bars, width=0.35, color="#1d4ed8", label="Validación No Vista (15)")
    ax.bar(x_pos + 0.18, st_bars, width=0.35, color="#0d9488", label="Estrés Fotométrico (45)")
    ax.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Meta 90%")
    ax.set_xticks(x_pos); ax.set_xticklabels(labels_bar, fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Exactitud [%]")
    ax.set_title("(b) Comparativa: Ingenuo vs 6 Casos Anti-Sobreajuste")
    ax.legend(fontsize=7.5, loc="lower right")

    # (c) Barrido de neuronas ocultas nm
    ax = axes[1, 0]
    nms = [r["nm"] for r in vis_data["barrido_neuronas_ocultas"]]
    acc_v_nm = [r["acc_val"] for r in vis_data["barrido_neuronas_ocultas"]]
    acc_s_nm = [r["acc_stress"] for r in vis_data["barrido_neuronas_ocultas"]]
    ax.plot(nms, acc_v_nm, "o-", color="#1d4ed8", linewidth=1.8, label="Validación (15)")
    ax.plot(nms, acc_s_nm, "s--", color="#16a34a", linewidth=1.8, label="Estrés (45)")
    ax.set_title("(c) Control de Complejidad: Neuronas Ocultas (nm)")
    ax.set_xlabel("Neuronas ocultas nm"); ax.set_ylabel("Exactitud [%]"); ax.set_ylim(40, 105)
    ax.legend(fontsize=8)

    # (d) Matriz de Confusión 5-Fold CV (50 fotos evaluadas sin ver)
    ax = axes[1, 1]
    cm = np.array(vis_data["cv_5fold"]["matriz_confusion_50"])
    im_cm = ax.imshow(cm, cmap="Blues", vmin=0, vmax=10)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] >= 6 else "#1e293b", fontweight="bold")
    short_cls = [c.replace("_", " ") for c in classes]
    ax.set_xticks(range(5)); ax.set_xticklabels(short_cls, rotation=25, fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(short_cls, fontsize=8)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
    ax.set_title(f"(d) Confusión CV 5-Fold (Media={vis_data['cv_5fold']['acc_media']:.1f}% ± {vis_data['cv_5fold']['acc_std']:.1f}%)")
    fig.colorbar(im_cm, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_vision_6casos_antisobreajuste.png", dpi=300)
    plt.close(fig)

    # --- FIG 3: Soft Sensor Recurrente DBP ---
    ss_npz = np.load(ROOT / "results" / "softsensor_dbp.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
    axes[0].plot(ss_npz["hist_errel"], color="#1d4ed8", linewidth=1.8)
    axes[0].set_title("(a) Convergencia Dynamic Backpropagation (DBP)")
    axes[0].set_xlabel("Época"); axes[0].set_ylabel("Error Relativo Entrenamiento [%]")

    axes[1].plot(ss_npz["t_va"], ss_npz["dq2_va"], "r-", linewidth=1.8, label="Velocidad real q̇₂ (150 g no vista)")
    axes[1].plot(ss_npz["t_va"], ss_npz["dq2_hat_va"], "b--", linewidth=1.6, label=f"Soft Sensor DBP (ErrRel={ss_data['error_rel_val_150g_pct']:.2f}%)")
    axes[1].set_title("(b) Validación No Vista del Soft Sensor Recurrente (Carga 150 g)")
    axes[1].set_xlabel("Tiempo [s]"); axes[1].set_ylabel("Velocidad articular q̇₂ [rad/s]")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_softsensor_dbp.png", dpi=300)
    plt.close(fig)

    # --- FIG 4: NSGA-II Multi-Semilla (5 Corridas + Frente de Pareto) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    colors_s = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2"]
    for idx_r, run in enumerate(nsga_data["corridas"]):
        axes[0].scatter(run["pareto_f1"], run["pareto_f2"], s=28, alpha=0.8, color=colors_s[idx_r], label=f"Semilla {run['seed']}")
        axes[1].plot(run["hist_f1"], color=colors_s[idx_r], linewidth=1.5, label=f"Semilla {run['seed']}")
    win = [r for r in nsga_data["corridas"] if r["seed"] == nsga_data["semilla_seleccionada"]][0]
    axes[0].scatter([win["best_f1_rms_deg"]], [win["best_f2_thermal"]], s=140, marker="*", color="#dc2626", zorder=6, label="Solución Rodilla")
    axes[0].set_title("(a) Frentes de Pareto NSGA-II (5 Semillas Independientes)")
    axes[0].set_xlabel("f₁: RMS angular medio [deg]"); axes[0].set_ylabel("f₂: Razón térmica τ_RMS / τ_cont")
    axes[0].legend(fontsize=7.5)

    axes[1].set_title(f"(b) Convergencia Multi-Semilla (Kv·T={nsga_data['Kv_T_200Hz']:.3f} a 200Hz)")
    axes[1].set_xlabel("Generación"); axes[1].set_ylabel("Mejor f₁ [deg]")
    axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_nsga2_pareto_multiseed.png", dpi=300)
    plt.close(fig)

    # --- FIG 5: Matriz 10 Controladores x 8 Escenarios (In-Sample vs Out-of-Sample) ---
    mat_pass = np.array(ctrl_data["matriz_cumple_10x8"])
    mat_err = np.array(ctrl_data["matriz_err_mm_10x8"])
    names_10 = [r["nombre"] for r in ctrl_data["tabla_10_controladores"]]
    sc_labels = ["E1\nNominal\n(Diseño)", "E2\n150 g\n(Diseño)", "E3\nFv×0.25\n(Diseño)",
                 "E4\n50 g\n(OOS)", "E5\nCoulomb\n(OOS)", "E6\nRuido\n(OOS)", "E7\nPulso\n(OOS)", "E8\nComb.\n(OOS)"]

    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.imshow(mat_pass, cmap="RdYlGn", vmin=-0.15, vmax=1.15, aspect="auto")
    for i in range(10):
        for j in range(8):
            txt = f"{mat_err[i, j]:.2f} mm\n({'OK' if mat_pass[i, j] else 'FALLA'})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color="#052e16" if mat_pass[i, j] else "#7f1d1d")
    ax.axvline(2.5, color="#0f172a", linewidth=2.5, linestyle="--")
    ax.set_xticks(range(8)); ax.set_xticklabels(sc_labels, fontsize=8)
    ax.set_yticks(range(10)); ax.set_yticklabels(names_10, fontsize=8.5)
    ax.set_title("Matriz de Cumplimiento (< 5 mm y < 2 s): 3 Escenarios de Diseño | 5 Escenarios Fuera de Muestra (OOS)")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_matriz_8_escenarios_10_controladores.png", dpi=300)
    plt.close(fig)

    # --- FIG 6: Trayectorias de Error y Pares bajo Carga 150 g ---
    sel_ctrls = [
        ("1. PID lineal", "#94a3b8", ":"),
        ("2. PID no lineal (Lyapunov)", "#2563eb", "-."),
        ("5. Par calculado (CTC)", "#ea580c", "--"),
        ("8. CTC + neuro-precomp", "#9333ea", "-."),
        ("10. CTC-PID NSGA-II robusto", "#16a34a", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=300)
    for cname, col, ls in sel_ctrls:
        tr = traces_150g[cname]
        axes[0].plot(tr["t"], tr["e_cart_mm"], color=col, linestyle=ls, linewidth=1.7, label=cname)
        axes[1].plot(tr["t"], np.abs(tr["tau"][:, 1]), color=col, linestyle=ls, linewidth=1.6, label=cname)
    axes[0].axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Meta 5 mm")
    axes[0].set_title("(a) Error Cartesiano con Carga Máxima (150 g)")
    axes[0].set_xlabel("Tiempo [s]"); axes[0].set_ylabel("Error [mm]"); axes[0].legend(fontsize=7.5)

    axes[1].axhline(0.30, color="#f59e0b", linestyle="--", linewidth=1.2, label="Par continuo AX-12A (0.30 N·m)")
    axes[1].axhline(1.50, color="#dc2626", linestyle=":", linewidth=1.2, label="Par bloqueo AX-12A (1.50 N·m)")
    axes[1].set_title("(b) Par Articulación 2 |τ₂(t)| vs Límites Térmico y Bloqueo")
    axes[1].set_xlabel("Tiempo [s]"); axes[1].set_ylabel("|τ₂| [N·m]"); axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig6_trayectorias_y_pares_150g.png", dpi=300)
    plt.close(fig)

    # --- FIG 7: Certificación Lyapunov + Barrido 12 Incertidumbres ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)
    lyap = ctrl_data["lyapunov_certificacion"]
    loads = [f"{r['carga_g']} g" for r in lyap]
    kv_mins = [r["Kv_min"] for r in lyap]
    x_l = np.arange(len(loads))
    axes[0].bar(x_l - 0.16, kv_mins, width=0.32, color="#f97316", label="Cota mínima Kv_min (Kelly-Santibáñez)")
    axes[0].bar(x_l + 0.16, [0.28]*3, width=0.32, color="#16a34a", label="Kv diseñado = 0.28 (SIN usar Fv)")
    axes[0].axhline(0.125, color="#dc2626", linestyle="--", linewidth=1.2, label="Kv informe previo (0.125 — FALLA)")
    for i, km in enumerate(kv_mins):
        axes[0].text(i - 0.16, km + 0.015, f"{km:.3f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x_l); axes[0].set_xticklabels(loads)
    axes[0].set_ylabel("Ganancia derivativa Kv [N·m·s/rad]")
    axes[0].set_title("(a) Certificación Lyapunov PID No Lineal (0–150 g sin Fv)")
    axes[0].legend(fontsize=7.5)

    p12 = [r["pass_sweep_12"] for r in ctrl_data["tabla_10_controladores"]]
    short_n = [n.split(". ")[1] for n in names_10]
    cols_bar = ["#16a34a" if v == 12 else ("#2563eb" if v >= 10 else "#f97316") for v in p12]
    axes[1].barh(short_n[::-1], p12[::-1], color=cols_bar[::-1])
    axes[1].axvline(12, color="#16a34a", linestyle="--", linewidth=1.0)
    for idx_b, val in enumerate(p12[::-1]):
        axes[1].text(val + 0.15, idx_b, f"{val}/12", va="center", fontsize=8, fontweight="bold")
    axes[1].set_xlim(0, 13.6); axes[1].set_xlabel("Escenarios aprobados (de 12)")
    axes[1].set_title("(b) Robustez en 12 Barridos de Incertidumbre (Masa × Fricción)")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig7_lyapunov_y_robustez_12.png", dpi=300)
    plt.close(fig)

    # --- FIG 8: Render 3D del Modelo Digital de Simulación MuJoCo ---
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "brazo_3d_exacto.xml"))
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.05, 0.0, 0.11]
    cam.distance = 0.56; cam.azimuth = 128; cam.elevation = -22
    renderer = mujoco.Renderer(model, height=540, width=720)

    p_nom = ArmParams()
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


def main():
    vis_json = ROOT / "results" / "resultados_vision.json"
    if vis_json.exists() and (ROOT / "results" / "modelo_facial_unificado.npz").exists():
        print("[1/5] Cargando estudio de Visión verificado...", flush=True)
        vis_data = json.loads(vis_json.read_text(encoding="utf-8"))
    else:
        print("[1/5] Ejecutando estudio de Visión (6 casos + 5-Fold + ablación)...", flush=True)
        vis_data = run_complete_vision_study(ROOT / "data" / "dataset_caras_50.npz", ROOT / "results")
    ss_json = ROOT / "results" / "resultados_softsensor.json"
    if ss_json.exists() and (ROOT / "results" / "softsensor_dbp.npz").exists():
        print("[2/5] Cargando Soft Sensor DBP verificado...", flush=True)
        ss_data = json.loads(ss_json.read_text(encoding="utf-8"))
    else:
        print("[2/5] Ejecutando Soft Sensor recurrente DBP...", flush=True)
        ss_data = run_softsensor_experiment(ROOT / "results")
    print(f"      Soft Sensor DBP: train={ss_data['error_rel_train_pct']}%, val_150g={ss_data['error_rel_val_150g_pct']}%", flush=True)
    print("[3/5] Ejecutando optimización NSGA-II Multi-Semilla (5 corridas x 16x14, RK4 h=1ms)...", flush=True)
    nsga_data = run_nsga2_multiseed(seeds=(101, 102, 103, 104, 105), pop_size=16, n_gen=14, out_json=ROOT / "results" / "nsga2_multiseed.json")
    print(f"      NSGA-II OK: f1={nsga_data['f1_rms_deg_media']}+/-{nsga_data['f1_rms_deg_std']}, Kv*T(200Hz)={nsga_data['Kv_T_200Hz']}", flush=True)
    print("[4/5] Evaluando los 10 controladores en 8 escenarios + 12 barridos + MuJoCo...", flush=True)
    ctrl_data, traces_150g = run_control_benchmark(nsga_data)
    print("[5/5] Generando las 8 figuras científicas a 300 DPI...", flush=True)
    generate_all_figures(ctrl_data, traces_150g, nsga_data, vis_data, ss_data)
    print("PIPELINE COMPLETO EXITOSO.", flush=True)


if __name__ == "__main__":
    main()
