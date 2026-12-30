# -*- coding: utf-8 -*-
"""
generar_extras_informe.py — Genera los experimentos y figuras complementarias exigidas
para el brazo robótico 3 GDL (Espacio de Trabajo, Referencias y Arquitectura Multimodo):
  1. Comparativa real de 4 perfiles de referencia con PID No Lineal (Lyapunov):
       Escalón, Articular Lineal, Articular Cúbico y Articular Quíntico C²
       (par máximo, energía integral de par, velocidad pico, error final, t_s).
  2. Mapa de Espacio de Trabajo y Manipulabilidad de Yoshikawa w(q) en el plano radial
       con Home, Pick y las 5 estaciones de los integrantes + tabla de índices.
  3. Diagrama vectorial limpio (300 DPI) de Arquitectura Multimodo + Máquina de Estados.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dinamica_3gdl import (
    ArmParams,
    Q_HOME,
    TEAM_STATIONS,
    fk,
    ik,
    manipulability,
)
from controladores_10 import PIDNoLinealLyapunov, simulate_closed_loop

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.grid": True, "grid.alpha": 0.25,
})


class GenericRefTrajectory:
    """Trayectoria por tramos con perfil configurable: step, linear, cubic, quintic."""

    def __init__(self, waypoints, times, kind="quintic"):
        self.wp = [np.asarray(w, dtype=float) for w in waypoints]
        self.tt = [float(x) for x in times]
        self.kind = kind

    def __call__(self, t: float):
        if t <= self.tt[0]:
            return self.wp[0].copy(), np.zeros(3), np.zeros(3)
        if t >= self.tt[-1]:
            return self.wp[-1].copy(), np.zeros(3), np.zeros(3)
        for k in range(len(self.tt) - 1):
            if self.tt[k] <= t < self.tt[k + 1]:
                T = self.tt[k + 1] - self.tt[k]
                u = (t - self.tt[k]) / T
                dq = self.wp[k + 1] - self.wp[k]
                if self.kind == "step":
                    return self.wp[k + 1].copy(), np.zeros(3), np.zeros(3)
                if self.kind == "linear":
                    return self.wp[k] + u * dq, dq / T, np.zeros(3)
                if self.kind == "cubic":
                    s = 3 * u**2 - 2 * u**3
                    ds = (6 * u - 6 * u**2) / T
                    dds = (6 - 12 * u) / (T**2)
                    return self.wp[k] + s * dq, ds * dq, dds * dq
                # quintic
                s = 10 * u**3 - 15 * u**4 + 6 * u**5
                ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / T
                dds = (60 * u - 180 * u**2 + 120 * u**3) / (T**2)
                return self.wp[k] + s * dq, ds * dq, dds * dq
        return self.wp[-1].copy(), np.zeros(3), np.zeros(3)


def main():
    p = ArmParams()
    fig_dir = ROOT / "results" / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Copiar logo oficial UNI si existe en el workspace
    logo_src = ROOT.parent / "EXAMEN PARCIAL" / "ROBOT_IA_3DOF_v0" / "ROBOT_IA_3DOF_v0" / "logo_uni.png"
    if logo_src.exists():
        shutil.copy2(logo_src, fig_dir / "logo_uni.png")

    # ------------------------------------------------------------------
    # 1) Puntos y estaciones: alcance, manipulabilidad y margen articular
    # ------------------------------------------------------------------
    q2_grid = np.linspace(p.q_min[1], p.q_max[1], 120)
    q3_grid = np.linspace(p.q_min[2], p.q_max[2], 120)
    Q2, Q3 = np.meshgrid(q2_grid, q3_grid)
    R_map = p.l1 * np.cos(Q2) + p.l2 * np.cos(Q2 + Q3)
    Z_map = p.d1 + p.l1 * np.sin(Q2) + p.l2 * np.sin(Q2 + Q3)
    W_map = np.abs(-p.l1 * p.l2 * np.sin(Q3) * R_map)
    w_max = float(np.max(W_map))

    key_points = [("Home", fk(p, Q_HOME)), ("Pick (B)", np.array([0.160, -0.040, 0.120]))]
    for name, xyz in TEAM_STATIONS.items():
        key_points.append((f"Est. {name.replace('_', ' ')}", xyz))

    stations_table = []
    for label, xyz in key_points:
        q = Q_HOME if label == "Home" else ik(p, xyz, elbow=-1)
        w_val = manipulability(p, q)
        r_dist = float(np.hypot(np.hypot(xyz[0], xyz[1]), xyz[2] - p.d1))
        reach_pct = 100.0 * r_dist / (p.l1 + p.l2)
        margins = np.minimum((q - p.q_min) / (p.q_max - p.q_min), (p.q_max - q) / (p.q_max - p.q_min))
        stations_table.append({
            "punto": label,
            "xyz_mm": [round(float(v * 1000.0), 1) for v in xyz],
            "q_rad": [round(float(v), 3) for v in q],
            "alcance_pct": round(reach_pct, 1),
            "manipulabilidad_pct": round(100.0 * w_val / w_max, 1),
            "margen_articular_pct": round(100.0 * float(np.min(margins)), 1),
        })

    # ------------------------------------------------------------------
    # 2) Comparación real de 4 referencias (Escalón, Lineal, Cúbico, Quíntico)
    # ------------------------------------------------------------------
    q_pick = ik(p, np.array([0.160, -0.040, 0.120]), elbow=-1)
    q_place = ik(p, TEAM_STATIONS["Amit"], elbow=-1)
    wp = [Q_HOME, q_pick, q_place]
    tt = [0.0, 0.72, 1.60]
    p_50g = p.with_uncertainty(payload=0.050)
    ctrl_pid = PIDNoLinealLyapunov(p, Kp=22.0, Ki=1.8, Kv=0.28)

    ref_specs = [
        ("step",    "Escalón (punto a punto)", "#dc2626", ":"),
        ("linear",  "Articular lineal",        "#f59e0b", "-."),
        ("cubic",   "Articular cúbico C¹",     "#2563eb", "--"),
        ("quintic", "Articular quíntico C²",   "#16a34a", "-"),
    ]
    ref_results = []
    ref_traces = {}
    dt = 0.005
    for kind, label, col, ls in ref_specs:
        trj = GenericRefTrajectory(wp, tt, kind=kind)
        sim = simulate_closed_loop(p_50g, ctrl_pid, trj, T_total=1.95, dt=dt, n_sub=5)
        u_energy = float(dt * np.sum(sim["tau"] ** 2))
        v_peak = float(np.max(np.abs(sim["dq"])))
        ref_results.append({
            "tipo": kind,
            "nombre": label,
            "tau_peak_Nm": round(sim["tau_peak_Nm"], 3),
            "energia_tau2_dt": round(u_energy, 3),
            "vel_pico_rads": round(v_peak, 2),
            "err_final_mm": round(sim["err_final_mm"], 2),
            "t_settle_s": round(sim["t_settle_s"], 2) if np.isfinite(sim["t_settle_s"]) else None,
            "pct_sat": round(sim["pct_sat"], 1),
        })
        ref_traces[kind] = (label, col, ls, sim["t"], np.max(np.abs(sim["tau"]), axis=1), sim["e_cart_mm"])

    # --- FIG 9: Espacio de trabajo + Comparativa de 4 referencias ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=300)
    sc = axes[0].scatter(R_map.ravel() * 1000.0, Z_map.ravel() * 1000.0, c=(100.0 * W_map.ravel() / w_max), cmap="viridis", s=3, alpha=0.85)
    axes[0].axvline(0.0, color="#ef4444", linestyle="--", linewidth=1.1, label="Singularidad hombro (r=0)")

    # Agrupar puntos con idénticas coordenadas (r, z) para evitar solapamiento de etiquetas
    grouped = {}
    for row in stations_table:
        x, y, z = row["xyz_mm"]
        r_mm = round(float(np.hypot(x, y)), 1)
        z_mm = round(float(z), 1)
        grouped.setdefault((r_mm, z_mm), []).append(row["punto"])

    label_offsets = {
        (228.5, 134.0): ((228.5, 134.0), (168.0, 265.0), "^", "Home"),
        (164.9, 120.0): ((164.9, 120.0), (22.0, 95.0), "s", "Pick (B)"),
        (196.8, 165.0): ((196.8, 165.0), (18.0, 232.0), "o", "Est. Jose Luis / Raquel"),
        (196.8, 150.0): ((196.8, 150.0), (14.0, 15.0), "o", "Est. Amit / Franklin / Yasmin"),
    }
    for (r_mm, z_mm), names in grouped.items():
        if (r_mm, z_mm) in label_offsets:
            xy, xytext, mk, txt = label_offsets[(r_mm, z_mm)]
        else:
            xy, xytext, mk, txt = (r_mm, z_mm), (r_mm + 8.0, z_mm + 12.0), "o", " / ".join(names)
        axes[0].scatter([xy[0]], [xy[1]], s=62, marker=mk, edgecolor="white", facecolor="#dc2626", zorder=7)
        axes[0].annotate(
            txt, xy=xy, xytext=xytext, fontsize=7.6, color="white", fontweight="bold", zorder=8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", alpha=0.88, edgecolor="#e2e8f0", lw=0.7),
            arrowprops=dict(arrowstyle="-|>", color="#f8fafc", lw=1.1, shrinkA=2, shrinkB=4),
        )
    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.88)
    axes[0].set_title("(a) Espacio de Trabajo y Manipulabilidad de Yoshikawa")
    axes[0].set_xlabel("Alcance radial r [mm]")
    axes[0].set_ylabel("Altura z [mm]")
    cb = fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.04)
    cb.set_label("w(q) [% máximo]")

    for kind in ("step", "linear", "cubic", "quintic"):
        lab, col, ls, t, tau_max_t, _ = ref_traces[kind]
        axes[1].plot(t, tau_max_t, color=col, linestyle=ls, linewidth=1.6, label=lab)
    axes[1].axhline(1.50, color="#7f1d1d", linestyle=":", linewidth=1.1, label="Par bloqueo AX-12A (1.50 N·m)")
    axes[1].set_title("(b) Esfuerzo Pico max|τᵢ(t)| según Perfil de Referencia (50 g)")
    axes[1].set_xlabel("Tiempo [s]")
    axes[1].set_ylabel("Máximo par articular [N·m]")
    axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig9_espacio_trabajo_y_referencias.png", dpi=300)
    plt.close(fig)

    # --- FIG 10: Diagrama de Arquitectura Multimodo + Máquina de Estados ---
    fig, ax = plt.subplots(figsize=(12.6, 5.9), dpi=300)
    ax.set_xlim(0, 12.6); ax.set_ylim(0, 5.9); ax.axis("off")
    ax.set_title("Arquitectura Integrada Multimodo y Máquina de Estados (Percepción → Supervisor → Control 3 GDL → MuJoCo)", fontsize=10.5, fontweight="bold", pad=8)

    def box(x, y, w, h, title, body, fc="#eff6ff", ec="#1d4ed8", tc="#1e3a8a", title_pad=0.16):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - title_pad, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=tc)
        if body:
            ax.text(x + w/2, y + (h - title_pad)/2 - 0.14, body, ha="center", va="center", fontsize=7.4, color="#1e293b")

    def arrow(x1, y1, x2, y2, label="", vertical_side=False):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.45))
        if label:
            if vertical_side:
                ax.text(x1 + 0.14, (y1 + y2)/2, label, ha="left", va="center", fontsize=7.3, color="#1e293b", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
            else:
                ax.text((x1 + x2)/2, (y1 + y2)/2 + 0.12, label, ha="center", va="bottom", fontsize=7.1, color="#1e293b", fontweight="bold")

    # Nivel superior: Percepción y Supervisor
    box(0.25, 4.15, 2.55, 1.38, "1. Entrada Visual", "Foto RGB equipo\n(10 únicas/persona,\n0 fuga TIMEBURST)", "#f0fdf4", "#15803d", "#14532d")
    box(3.35, 4.15, 3.15, 1.38, "2. MLP Facial Unificado", "HOG+YCbCr (920) -> PCA-24\nMLP 25-12-5 (Sig2+Bias+L2)\nUmbral OOF = 0.60 (200 OOD)", "#f0fdf4", "#15803d", "#14532d")
    box(7.05, 4.15, 2.55, 1.38, "3. Regla de Decisión", "conf >= 0.60: Autoriza\nconf < 0.60: Bloqueado\n(Solo disparador simulado)", "#fefce8", "#ca8a04", "#713f12")
    box(10.10, 4.15, 2.25, 1.38, "4. Estación Asignada", "Amit / Franklin /\nJose Luis / Raquel /\nYasmin -> XYZ meta", "#eff6ff", "#1d4ed8", "#1e3a8a")

    arrow(2.88, 4.84, 3.27, 4.84)
    arrow(6.58, 4.84, 6.97, 4.84, "probs")
    arrow(9.68, 4.84, 10.02, 4.84, "ID")

    # Nivel medio: Máquina de Estados Supervisor (generous title clearance)
    box(0.25, 2.02, 12.10, 1.50, "5. Supervisor — Máquina de Estados Finita (Pick & Place C²)", "", "#f8fafc", "#475569", "#0f172a", title_pad=0.14)
    states = [
        (0.55,  "REPOSO\n(Home)", "#e2e8f0", "#475569"),
        (2.90,  "VERIFICAR\nROSTRO", "#fef9c3", "#ca8a04"),
        (5.25,  "TRAMO 1\nHome -> Pick", "#dbeafe", "#2563eb"),
        (7.60,  "TRAMO 2\nPick -> Estación", "#dcfce7", "#16a34a"),
        (10.00, "ESTABLECIDO\n(Err <= 5 mm)", "#ede9fe", "#7c3aed"),
    ]
    for sx, stxt, sfc, sec in states:
        r = patches.FancyBboxPatch((sx, 2.16), 1.98, 0.78, boxstyle="round,pad=0.05", facecolor=sfc, edgecolor=sec, linewidth=1.2)
        ax.add_patch(r)
        ax.text(sx + 0.99, 2.55, stxt, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0f172a")
    for i in range(4):
        arrow(states[i][0] + 2.02, 2.55, states[i+1][0] - 0.04, 2.55)
    arrow(11.15, 4.06, 11.15, 3.61, "q_d(t)", vertical_side=True)

    # Nivel inferior: Control Multimodo + Soft Sensor DBP + MuJoCo
    box(0.25, 0.20, 4.15, 1.28, "6. Selector de 10 Controladores (ZOH 200 Hz)", "PID, PID-Lyapunov, PD+g, PD+, CTC, Difuso,\nCLIK-DLS, CTC+Neuro-RBF, LQR, CTC-NSGA-II\nSaturación [1.8, 1.5, 1.5] N·m | Ciclo D_max", "#eff6ff", "#1d4ed8", "#1e3a8a")
    box(4.95, 0.20, 3.55, 1.28, "7. Modelo Digital 3D MuJoCo", "brazo_3d_exacto.xml (RK4 h=1 ms)\nVerificación cruzada de software\nConcordancia 9.0e-17 m / 2.1e-9", "#faf5ff", "#7c3aed", "#4c1d95")
    ss_m5 = json.loads((ROOT / "results" / "resultados_softsensor.json").read_text(encoding="utf-8"))["resumen_5_trayectorias_no_vistas"]["rnn_dbp_recurrente_12n"]
    box(9.05, 0.20, 3.30, 1.28, "8. Soft Sensor Recurrente DBP", f"RNN-DBP 5-12-1 (Softsensor2.m)\nEstima q̇₂ con ruido de encoder\n{ss_m5['media_pct']:.2f}% ± {ss_m5['std_pct']:.2f}% (5 tray. no vistas)", "#ecfeff", "#0e7490", "#164e63")

    arrow(2.30, 1.93, 2.30, 1.57, "qd, dqd, ddqd", vertical_side=True)
    arrow(4.48, 0.94, 4.87, 0.94, "τ(k)")
    arrow(8.58, 0.84, 8.97, 0.84, "q₂, τ₂")
    ax.annotate("", xy=(4.48, 0.56), xytext=(4.87, 0.56), arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.25, ls="--"))
    ax.text(4.68, 0.34, "q, dq", ha="center", fontsize=6.9, color="#475569", fontweight="bold")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig10_arquitectura_y_maquina_estados.png", dpi=300)
    plt.close(fig)

    out = {"estaciones": stations_table, "comparacion_4_referencias_50g": ref_results}
    (ROOT / "results" / "extras_trayectorias_estaciones.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Estaciones:", len(stations_table))
    for r in ref_results:
        print(f"  {r['nombre']:26s} | tau_pk={r['tau_peak_Nm']:.3f} Nm | E={r['energia_tau2_dt']:.3f} | v_pk={r['vel_pico_rads']:.2f} | err={r['err_final_mm']:.2f} mm | sat={r['pct_sat']}%")


if __name__ == "__main__":
    main()
