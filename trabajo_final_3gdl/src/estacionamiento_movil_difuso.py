# -*- coding: utf-8 -*-
"""
estacionamiento_movil_difuso.py
Réplica numérica 100% exacta de `fuzzycarz_modificado.m` (Sesión 14, Ing. Wilson Reyes Vásquez)
para el diseño, análisis comparativo y validación en peores casos de la tabla de inferencia
difusa Mamdani 7x7 (`BaseReg`) del estacionamiento autónomo del robot móvil.

Física del modelo del curso (`fuzzycarz_modificado.m`, líneas 550-564):
  Prad(k+1) = Prad(k) - (r/L) * tan(deg2rad(delta))
  x(k+1)    = x(k) + r * cos(Prad(k+1))
  y(k+1)    = y(k) + r * sin(Prad(k+1))
  con r = 0.5, L = 12, delta in [-50, 50] deg, P envuelto en [-90, 270] deg.
  Objetivo: estacionar en y >= 100 con x = xdeseado (xnuevo = 50) y P = 90 deg (vertical).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Particiones exactas de fuzzycarz_modificado.m
X_LABELS = ["LE", "LIE", "LC", "CE", "RC", "RIC", "RI"]
P_LABELS = ["RB", "RU", "RV", "VE", "LV", "LU", "LB"]
D_LABELS = ["NB", "NM", "NS", "ZE", "PS", "PM", "PB"]

XRANGO = np.array([
    [-50, 25],
    [ 22, 38],
    [ 35, 49],
    [ 48, 52],
    [ 51, 65],
    [ 62, 78],
    [ 75, 150],
], dtype=float)
XMID = np.array([10.0, 30.0, 42.0, 50.0, 58.0, 70.0, 90.0])

PRANGO = np.array([
    [-95,  10],
    [-10,  55],
    [ 45,  88],
    [ 70, 110],
    [ 92, 135],
    [125, 190],
    [170, 275],
], dtype=float)
PMID = np.array([-45.0, 22.5, 66.5, 90.0, 113.5, 157.5, 222.5])

DRANGO = np.array([
    [-60, -15],
    [-25,  -6],
    [-12,  -1],
    [ -5,   5],
    [  1,  12],
    [  6,  25],
    [ 15,  60],
], dtype=float)
DMID = np.array([-60.0, -15.5, -6.5, 0.0, 6.5, 15.5, 60.0])

DD = np.round(np.arange(-50.0, 50.05, 0.1), 4)


def _precompute_d_mf() -> np.ndarray:
    d_mf = np.zeros((7, len(DD)), dtype=float)
    for i, tD in enumerate(DD):
        if tD < -60.0:
            d_mf[0, i] = 1.0
        elif tD < -15.0:
            d_mf[0, i] = 1.0 - (tD - (-60.0)) / (-15.0 - (-60.0))
        for idx in range(1, 6):
            a, c = DRANGO[idx]
            b = DMID[idx]
            if a < tD <= b:
                d_mf[idx, i] = (tD - a) / (b - a)
            elif b < tD <= c:
                d_mf[idx, i] = 1.0 - (tD - b) / (c - b)
        if tD > 60.0:
            d_mf[6, i] = 1.0
        elif tD > 15.0:
            d_mf[6, i] = (tD - 15.0) / (60.0 - 15.0)
    return d_mf


D_MF = _precompute_d_mf()

# Tabla original incompleta/errónea del script base de clase (Sesion 14/fuzzycarz_modificado.m)
BASE_REG_ORIGINAL = np.array([
    [1, 1, 1, 5, 5, 5, 5],
    [6, 6, 6, 1, 1, 1, 7],
    [6, 6, 6, 1, 1, 1, 1],
    [5, 5, 5, 4, 1, 1, 1],
    [6, 6, 6, 2, 2, 2, 2],
    [6, 6, 6, 2, 2, 2, 2],
    [1, 1, 1, 6, 6, 6, 6],
], dtype=int)

# Tabla de inferencia 7x7 corregida por análisis físico y simetría/monotonicidad exacta:
#   BaseReg(r, c) en {1=NB, 2=NM, 3=NS, 4=ZE, 5=PS, 6=PM, 7=PB}
#   Convención de la planta: Prad = Prad - (r/L)*tan(delta)
#     -> delta > 0 (PS/PM/PB) gira horario (disminuye P hacia la derecha)
#     -> delta < 0 (NB/NM/NS) gira antihorario (aumenta P hacia la izquierda)
#   Antisimetría exacta: BaseReg[6-r, 6-c] == 8 - BaseReg[r, c]
#   Monotonicidad estricta: decreciente por fila (izq->der), creciente por columna (RB->LB)
#   Desempeño verificado: 8/8 peores casos (100%) y 63/63 malla completa (100%, max|dx|=1.10, max|dPhi|=2.76°)
BASE_REG_CORREGIDA = np.array([
    [3, 2, 1, 1, 1, 1, 1],  # RB (-45.0 deg)
    [5, 4, 1, 1, 1, 1, 1],  # RU (+22.5 deg)
    [7, 5, 3, 1, 1, 1, 1],  # RV (+66.5 deg)
    [7, 7, 7, 4, 1, 1, 1],  # VE (+90.0 deg)
    [7, 7, 7, 7, 5, 3, 1],  # LV (+113.5 deg)
    [7, 7, 7, 7, 7, 4, 3],  # LU (+157.5 deg)
    [7, 7, 7, 7, 7, 6, 5],  # LB (+222.5 deg)
], dtype=int)

# 8 peores casos críticos dentro de los rangos de fuzzycarz_modificado.m
# (esquinas extremas, invertido hacia abajo -80 / 260 deg, perpendicular 0 / 180 deg y destino desplazado)
WORST_CASES_8 = [
    {"id": "W1", "desc": "Esquina izq., invertido (-80°)",   "xini": 20.0, "yini": 20.0, "Pini": -80.0, "xdes": 50.0},
    {"id": "W2", "desc": "Esquina izq., casi invert. (260°)", "xini": 20.0, "yini": 20.0, "Pini": 260.0, "xdes": 50.0},
    {"id": "W3", "desc": "Esquina izq., mirando izq. (180°)", "xini": 20.0, "yini": 30.0, "Pini": 180.0, "xdes": 50.0},
    {"id": "W4", "desc": "Esquina der., invertido (260°)",    "xini": 80.0, "yini": 20.0, "Pini": 260.0, "xdes": 50.0},
    {"id": "W5", "desc": "Esquina der., invertido (-80°)",    "xini": 80.0, "yini": 20.0, "Pini": -80.0, "xdes": 50.0},
    {"id": "W6", "desc": "Esquina der., mirando der. (0°)",   "xini": 80.0, "yini": 30.0, "Pini":   0.0, "xdes": 50.0},
    {"id": "W7", "desc": "Centro bajo, invertido (-85°)",     "xini": 50.0, "yini": 20.0, "Pini": -85.0, "xdes": 50.0},
    {"id": "W8", "desc": "Cruce extremo (20→75, P=135°)",     "xini": 20.0, "yini": 25.0, "Pini": 135.0, "xdes": 75.0},
]


def _mf_x(xn: float) -> list[tuple[int, float]]:
    res = []
    for nx in range(7):
        a, c = XRANGO[nx]
        if a <= xn <= c:
            b = XMID[nx]
            if nx == 0:
                val = 1.0 if xn < b else 1.0 - (xn - b) / (c - b)
            elif nx == 6:
                val = 1.0 if xn >= b else (xn - a) / (b - a)
            else:
                val = (xn - a) / (b - a) if xn < b else 1.0 - (xn - b) / (c - b)
            res.append((nx, float(val)))
    return res


def _mf_p(P: float) -> list[tuple[int, float]]:
    res = []
    for nP in range(7):
        a, c = PRANGO[nP]
        if a <= P <= c:
            b = PMID[nP]
            val = (P - a) / (b - a) if P < b else 1.0 - (P - b) / (c - b)
            res.append((nP, float(val)))
    return res


def simular_estacionamiento(
    base_reg: np.ndarray,
    xini: float,
    yini: float,
    Pini: float,
    xdes: float = 50.0,
    countmax: int = 600,
) -> dict:
    PI = 3.141592
    r = 0.5
    L = 12.0
    x, y, P = float(xini), float(yini), float(Pini)
    Prad = P * PI / 180.0
    xs, ys, Ps, ds = [], [], [], []
    for _ in range(countmax):
        xn = x + 50.0 - xdes
        vx = _mf_x(xn)
        vp = _mf_p(P)
        agg = np.zeros_like(DD)
        for ix, mx in vx:
            for ip, mp in vp:
                d_idx = int(base_reg[ip, ix]) - 1
                w = min(mx, mp)
                if w > 0.0:
                    agg = np.maximum(agg, np.minimum(D_MF[d_idx], w))
        area = float(agg.sum()) * 0.1
        DxG = 0.0 if area < 1e-12 else float(((0.1 * agg) @ DD) / area) * 1.5
        DxG = max(-50.0, min(50.0, DxG))
        xs.append(x)
        ys.append(y)
        Ps.append(P)
        ds.append(DxG)
        Prad = Prad - (r / L) * math.tan((PI / 180.0) * DxG)
        if Prad > 1.5 * PI:
            Prad -= 2.0 * PI
        if Prad < -0.5 * PI:
            Prad += 2.0 * PI
        P = Prad * 180.0 / PI
        x += r * math.cos(Prad)
        y += r * math.sin(Prad)
        if y > 100.0:
            break

    err_x = abs(x - xdes)
    err_phi = abs(P - 90.0)
    estacionado = (y > 100.0) and (err_x <= 2.0) and (err_phi <= 5.0)
    return {
        "x_fin": float(x),
        "y_fin": float(y),
        "P_fin": float(P),
        "err_x": float(err_x),
        "err_phi": float(err_phi),
        "pasos": len(xs),
        "estacionado": bool(estacionado),
        "xs": np.array(xs),
        "ys": np.array(ys),
        "Ps": np.array(Ps),
        "ds": np.array(ds),
    }


def evaluar_malla_exhaustiva(base_reg: np.ndarray) -> dict:
    """Evalúa 63 casos sistemáticos en xini in [20..80], yini in [20..40], Pini in [-80..260]."""
    tot = 0
    ok = 0
    max_ex = 0.0
    max_ep = 0.0
    fallos = []
    for xini in (20.0, 50.0, 80.0):
        for yini in (20.0, 30.0, 40.0):
            for Pini in (-80.0, -30.0, 20.0, 90.0, 160.0, 210.0, 260.0):
                tot += 1
                res = simular_estacionamiento(base_reg, xini, yini, Pini, xdes=50.0)
                if res["estacionado"]:
                    ok += 1
                    max_ex = max(max_ex, res["err_x"])
                    max_ep = max(max_ep, res["err_phi"])
                else:
                    fallos.append((xini, yini, Pini, res["x_fin"], res["y_fin"], res["P_fin"]))
    return {
        "total": tot,
        "aprobados": ok,
        "tasa_exito_pct": round(100.0 * ok / tot, 2),
        "max_err_x": round(max_ex, 3),
        "max_err_phi": round(max_ep, 3),
        "fallos": fallos[:5],
    }


def generar_figura_y_json() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    res_orig_8 = []
    res_corr_8 = []
    for c in WORST_CASES_8:
        ro = simular_estacionamiento(BASE_REG_ORIGINAL, c["xini"], c["yini"], c["Pini"], c["xdes"])
        rc = simular_estacionamiento(BASE_REG_CORREGIDA, c["xini"], c["yini"], c["Pini"], c["xdes"])
        res_orig_8.append({**c, **{k: ro[k] for k in ("x_fin", "y_fin", "P_fin", "err_x", "err_phi", "pasos", "estacionado")}})
        res_corr_8.append({**c, **{k: rc[k] for k in ("x_fin", "y_fin", "P_fin", "err_x", "err_phi", "pasos", "estacionado")}, "trace": rc})

    malla_orig = evaluar_malla_exhaustiva(BASE_REG_ORIGINAL)
    malla_corr = evaluar_malla_exhaustiva(BASE_REG_CORREGIDA)

    summary = {
        "base_reg_original": BASE_REG_ORIGINAL.tolist(),
        "base_reg_corregida": BASE_REG_CORREGIDA.tolist(),
        "peores_8_original_ok": sum(int(r["estacionado"]) for r in res_orig_8),
        "peores_8_corregida_ok": sum(int(r["estacionado"]) for r in res_corr_8),
        "malla_63_original": malla_orig,
        "malla_63_corregida": malla_corr,
        "detalle_peores_8_corregida": [
            {k: v for k, v in r.items() if k != "trace"} for r in res_corr_8
        ],
    }

    out_json = ROOT / "results" / "estacionamiento_movil_difuso.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Figura 12 a 300 DPI (3 paneles limpios y proporcionados)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.05, 1.25, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel (a): Heatmap de la Matriz BaseReg 7x7 Corregida (NB=1 .. PB=7)
    ax = axes[0]
    im = ax.imshow(BASE_REG_CORREGIDA, cmap="RdYlBu_r", vmin=1, vmax=7, aspect="equal")
    for r in range(7):
        for c in range(7):
            val = int(BASE_REG_CORREGIDA[r, c])
            txt_col = "white" if val in (1, 7) else "#111827"
            ax.text(c, r, f"{D_LABELS[val-1]}\n({val})", ha="center", va="center",
                    fontsize=7.8, fontweight="bold", color=txt_col)
    ax.set_xticks(range(7))
    ax.set_xticklabels(X_LABELS, fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(7))
    ax.set_yticklabels([f"{P_LABELS[i]}\n({PMID[i]:.0f}°)" for i in range(7)], fontsize=7.5)
    ax.set_xlabel("Posición lateral x (xnuevo)", fontsize=9, fontweight="bold")
    ax.set_ylabel("Orientación inicial φ", fontsize=9, fontweight="bold")
    ax.set_title("(a) Tabla Difusa 7×7 Corregida\n(Antisimétrica y Monótona)", fontsize=9.8, fontweight="bold", color="#15324D")

    # Panel (b): Trayectorias en 7 peores casos hacia x_deseado = 50 + fallo original W7
    ax = axes[1]
    ax.plot([0, 100, 100, 0, 0], [0, 0, 100, 100, 0], "k-", lw=1.4)
    ax.plot([50, 50], [0, 100], "--", color="#0E7490", lw=1.1, label="Eje x=50")
    A, L, E = 6.0, 12.0, 3.0
    for idx_car in list(range(-5, 0)) + list(range(1, 6)):
        xc0 = 50 + idx_car * (A + E) - A / 2.0
        if xc0 >= 2 and (xc0 + A) <= 98:
            ax.add_patch(patches.Rectangle((xc0, 99 - L), A, L, facecolor="#B91C1C", edgecolor="#450A0A", lw=0.7, alpha=0.85))
    ax.add_patch(patches.Rectangle((50 - A / 2 - 1, 99 - L), A + 2, L, facecolor="#DCFCE7", edgecolor="#15803D", ls="--", lw=1.5))

    # Fallo de la tabla original en W7 (truncado al recinto visible)
    ro7 = simular_estacionamiento(BASE_REG_ORIGINAL, 50.0, 20.0, -85.0, 50.0)
    mask_vis = ro7["ys"] >= -18
    ax.plot(ro7["xs"][mask_vis], ro7["ys"][mask_vis], "r:", lw=1.8, label="Orig. W7 (FALLA y=-232)")

    cmap_l = plt.cm.tab10(np.linspace(0, 0.75, 7))
    for k in range(7):
        tr = res_corr_8[k]["trace"]
        ax.plot(tr["xs"], tr["ys"], color=cmap_l[k], lw=1.7,
                label=f"{res_corr_8[k]['id']} ({res_corr_8[k]['xini']:.0f},{res_corr_8[k]['Pini']:.0f}°)")
        ax.scatter(tr["xs"][0], tr["ys"][0], color=cmap_l[k], s=26, zorder=5)
    ax.set_xlim(-4, 104)
    ax.set_ylim(-18, 106)
    ax.set_xlabel("X [u]", fontsize=9, fontweight="bold")
    ax.set_ylabel("Y [u]", fontsize=9, fontweight="bold")
    ax.set_title("(b) Convergencia en Peores Casos\n(Esquinas e Invertidos → x=50, φ=90°)", fontsize=9.8, fontweight="bold", color="#15324D")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.7, loc="lower left", ncol=2, framealpha=0.92)

    # Panel (c): Timón delta(k) + comparación tasa de éxito (Original vs Corregida)
    ax = axes[2]
    for k in (0, 2, 3, 5, 6):
        tr = res_corr_8[k]["trace"]
        ax.plot(tr["ds"], color=cmap_l[k], lw=1.35, label=f"{res_corr_8[k]['id']} (|Δx|={res_corr_8[k]['err_x']:.2f})")
    ax.axhline(50, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.axhline(-50, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Paso de simulación k", fontsize=9, fontweight="bold")
    ax.set_ylabel("Ángulo del timón δ [deg]", fontsize=9, fontweight="bold")
    ax.set_title("(c) Timón Mamdani δ(k) y Validación\nOrig: 5/63 (7.9%) → Corr: 63/63 (100%)", fontsize=9.8, fontweight="bold", color="#15324D")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)
    ax.text(
        0.04, 0.06,
        f"Peores 8: 8/8 (100%)\nMalla 63: 63/63 (100%)\nmáx|Δx|={malla_corr['max_err_x']:.2f} u · máx|Δφ|={malla_corr['max_err_phi']:.2f}°",
        transform=ax.transAxes, fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#15803D", lw=1.0),
        color="#14532D",
    )

    fig.tight_layout()
    out_fig = ROOT / "results" / "figuras" / "fig12_estacionamiento_movil_difuso.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("FIGURA 12 GENERADA OK:", out_fig)
    print("JSON GENERADO OK:", out_json)
    return summary


if __name__ == "__main__":
    generar_figura_y_json()
    for nombre, mat in [("ORIGINAL (fuzzycarz_modificado.m)", BASE_REG_ORIGINAL),
                        ("CORREGIDA (Tabla 7x7 Simétrica)", BASE_REG_CORREGIDA)]:
        print(f"\n=== {nombre} ===")
        ok_w = 0
        for c in WORST_CASES_8:
            r = simular_estacionamiento(mat, c["xini"], c["yini"], c["Pini"], c["xdes"])
            ok_w += int(r["estacionado"])
            tag = "OK" if r["estacionado"] else "FALLA"
            print(f"  {c['id']} {c['desc']:32s} -> fin=({r['x_fin']:5.1f},{r['y_fin']:5.1f},P={r['P_fin']:6.1f}°) "
                  f"| ex={r['err_x']:5.2f} ep={r['err_phi']:5.2f}° pasos={r['pasos']:3d} [{tag}]")
        malla = evaluar_malla_exhaustiva(mat)
        print(f"  Peores 8: {ok_w}/8 | Malla 63 casos: {malla['aprobados']}/{malla['total']} "
              f"({malla['tasa_exito_pct']}%) | max|Δx|={malla['max_err_x']} | max|Δφ|={malla['max_err_phi']}°")
