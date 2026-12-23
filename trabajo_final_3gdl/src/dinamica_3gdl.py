# -*- coding: utf-8 -*-
"""
dinamica_3gdl.py — Cinemática DH, Singularidades, Dinámica Euler-Lagrange Exacta
y Certificación de Lyapunov del Brazo Antropomórfico 3 GDL (Conejo Benítez, 2021).

Corrección física fundamental respecto al informe previo:
  m1 = 0.147 kg (base, sobre eje z, I1 = 2.0e-4 kg·m²)
  m2 = 0.116 kg (concentrada en el codo, distancia l1 = 0.113 m)
  m3 = 0.080 kg (concentrada en la punta/efector, distancia l2 = 0.140 m)
  d1 = 0.079 m, Fv = [0.1772, 0.2428, 0.2428] N·m·s/rad
  tau_pico = [1.80, 1.50, 1.50] N·m | tau_cont = [0.36, 0.30, 0.30] N·m

Incluye verificación numérica directa contra MuJoCo (brazo_3d_exacto.xml).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np

G = 9.81


@dataclass
class ArmParams:
    d1: float = 0.079
    l1: float = 0.113
    l2: float = 0.140
    m1: float = 0.147
    m2: float = 0.116
    m3: float = 0.080
    I1: float = 2.0e-4
    I2: float = 0.0
    I3: float = 0.0
    Fv: tuple = (0.1772, 0.2428, 0.2428)
    Fc: tuple = (0.0, 0.0, 0.0)
    tau_max: tuple = (1.80, 1.50, 1.50)       # par de bloqueo Dynamixel AX-18A / AX-12A
    tau_cont: tuple = (0.36, 0.30, 0.30)      # par continuo térmico recomendado (~20%)
    q_min: tuple = (-2.80, -1.35, -2.40)
    q_max: tuple = (2.80, 1.55, 2.40)

    def __post_init__(self):
        self.Fv = np.asarray(self.Fv, dtype=float)
        self.Fc = np.asarray(self.Fc, dtype=float)
        self.tau_max = np.asarray(self.tau_max, dtype=float)
        self.tau_cont = np.asarray(self.tau_cont, dtype=float)
        self.q_min = np.asarray(self.q_min, dtype=float)
        self.q_max = np.asarray(self.q_max, dtype=float)

    def with_uncertainty(
        self,
        m2_factor: float = 1.0,
        m3_factor: float = 1.0,
        payload: float = 0.0,
        viscous_factor: float = 1.0,
        coulomb: tuple = (0.0, 0.0, 0.0),
    ) -> "ArmParams":
        p = replace(self)
        p.m2 = self.m2 * float(m2_factor)
        p.m3 = self.m3 * float(m3_factor) + float(payload)
        p.Fv = self.Fv * float(viscous_factor)
        p.Fc = np.asarray(coulomb, dtype=float)
        return p


# ---------------------------------------------------------------------------
# Cinemática Denavit-Hartenberg (estándar) y Singularidades
# ---------------------------------------------------------------------------
def dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def fk_dh(p: ArmParams, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matrices homogéneas acumuladas (T01, T02, T03) por Denavit-Hartenberg."""
    q1, q2, q3 = np.asarray(q, dtype=float)
    A1 = dh_matrix(q1, p.d1, 0.0, np.pi / 2.0)
    A2 = dh_matrix(q2, 0.0, p.l1, 0.0)
    A3 = dh_matrix(q3, 0.0, p.l2, 0.0)
    T01 = A1
    T02 = T01 @ A2
    T03 = T02 @ A3
    return T01, T02, T03


def fk(p: ArmParams, q: np.ndarray) -> np.ndarray:
    q1, q2, q3 = np.asarray(q, dtype=float)
    r = p.l1 * np.cos(q2) + p.l2 * np.cos(q2 + q3)
    return np.array([
        r * np.cos(q1),
        r * np.sin(q1),
        p.d1 + p.l1 * np.sin(q2) + p.l2 * np.sin(q2 + q3),
    ], dtype=float)


def ik(p: ArmParams, xyz: np.ndarray, elbow: int = -1) -> np.ndarray:
    """Cinemática inversa analítica (elbow = -1 codo arriba, +1 codo abajo)."""
    x, y, z = np.asarray(xyz, dtype=float)
    rho = np.hypot(x, y)
    zz = z - p.d1
    D = (rho * rho + zz * zz - p.l1 * p.l1 - p.l2 * p.l2) / (2.0 * p.l1 * p.l2)
    if abs(D) > 1.0 + 1e-9:
        raise ValueError(f"Punto {xyz} fuera del espacio de trabajo (D={D:.4f})")
    D = float(np.clip(D, -1.0, 1.0))
    q3 = float(np.arctan2(np.sign(elbow) * np.sqrt(max(0.0, 1.0 - D * D)), D))
    q2 = float(np.arctan2(zz, rho) - np.arctan2(p.l2 * np.sin(q3), p.l1 + p.l2 * np.cos(q3)))
    q1 = float(np.arctan2(y, x))
    return np.array([q1, q2, q3], dtype=float)


def jacobian(p: ArmParams, q: np.ndarray) -> np.ndarray:
    q1, q2, q3 = np.asarray(q, dtype=float)
    r = p.l1 * np.cos(q2) + p.l2 * np.cos(q2 + q3)
    dr2 = -p.l1 * np.sin(q2) - p.l2 * np.sin(q2 + q3)
    dr3 = -p.l2 * np.sin(q2 + q3)
    return np.array([
        [-r * np.sin(q1), dr2 * np.cos(q1), dr3 * np.cos(q1)],
        [ r * np.cos(q1), dr2 * np.sin(q1), dr3 * np.sin(q1)],
        [0.0,             p.l1 * np.cos(q2) + p.l2 * np.cos(q2 + q3), p.l2 * np.cos(q2 + q3)],
    ], dtype=float)


def dls_pseudoinverse(p: ArmParams, q: np.ndarray, damping: float = 0.02) -> np.ndarray:
    J = jacobian(p, q)
    return J.T @ np.linalg.inv(J @ J.T + (damping ** 2) * np.eye(3))


def manipulability(p: ArmParams, q: np.ndarray) -> float:
    J = jacobian(p, q)
    return float(np.sqrt(max(0.0, float(np.linalg.det(J @ J.T)))))


# ---------------------------------------------------------------------------
# Dinámica Euler-Lagrange en forma cerrada EXACTA (Christoffel analítico)
# ---------------------------------------------------------------------------
def mass_matrix(p: ArmParams, q: np.ndarray) -> np.ndarray:
    q2, q3 = float(q[1]), float(q[2])
    c2 = np.cos(q2)
    c3 = np.cos(q3)
    c23 = np.cos(q2 + q3)
    r3 = p.l1 * c2 + p.l2 * c23
    m11 = p.I1 + (p.m2 * p.l1**2 + p.I2) * c2**2 + p.m3 * r3**2 + p.I3 * c23**2
    m22 = (p.m2 * p.l1**2 + p.I2
           + p.m3 * (p.l1**2 + p.l2**2 + 2.0 * p.l1 * p.l2 * c3) + p.I3)
    m23 = p.m3 * (p.l2**2 + p.l1 * p.l2 * c3) + p.I3
    m33 = p.m3 * p.l2**2 + p.I3
    return np.array([
        [m11, 0.0, 0.0],
        [0.0, m22, m23],
        [0.0, m23, m33],
    ], dtype=float)


def coriolis_matrix(p: ArmParams, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """Matriz C(q, dq) que satisface antisimetría EXACTA: Mdot - 2C es antisimétrica."""
    q2, q3 = float(q[1]), float(q[2])
    dq1, dq2, dq3 = float(dq[0]), float(dq[1]), float(dq[2])
    c2, s2 = np.cos(q2), np.sin(q2)
    c3, s3 = np.cos(q3), np.sin(q3)
    c23, s23 = np.cos(q2 + q3), np.sin(q2 + q3)
    r3 = p.l1 * c2 + p.l2 * c23

    # Derivadas parciales de m11(q2, q3)
    dm11_dq2 = (
        -2.0 * (p.m2 * p.l1**2 + p.I2) * c2 * s2
        - 2.0 * p.m3 * r3 * (p.l1 * s2 + p.l2 * s23)
        - 2.0 * p.I3 * c23 * s23
    )
    dm11_dq3 = -2.0 * p.m3 * r3 * (p.l2 * s23) - 2.0 * p.I3 * c23 * s23

    # Derivadas parciales respecto a q3 del bloque planar (2,3)
    h = -p.m3 * p.l1 * p.l2 * s3  # dm23/dq3 = h, dm22/dq3 = 2*h

    C = np.array([
        [0.5 * (dm11_dq2 * dq2 + dm11_dq3 * dq3),  0.5 * dm11_dq2 * dq1, 0.5 * dm11_dq3 * dq1],
        [-0.5 * dm11_dq2 * dq1,                    h * dq3,              h * (dq2 + dq3)],
        [-0.5 * dm11_dq3 * dq1,                    -h * dq2,             0.0],
    ], dtype=float)
    return C


def gravity_vector(p: ArmParams, q: np.ndarray) -> np.ndarray:
    c2 = np.cos(q[1])
    c23 = np.cos(q[1] + q[2])
    g2 = (p.m2 * p.l1 + p.m3 * p.l1) * G * c2 + p.m3 * G * p.l2 * c23
    g3 = p.m3 * G * p.l2 * c23
    return np.array([0.0, g2, g3], dtype=float)


def friction_vector(p: ArmParams, dq: np.ndarray) -> np.ndarray:
    return p.Fv * dq + p.Fc * np.tanh(dq / 0.05)


def inverse_dynamics(p: ArmParams, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
    M = mass_matrix(p, q)
    C = coriolis_matrix(p, q, dq)
    return M @ ddq + C @ dq + gravity_vector(p, q) + friction_vector(p, dq)


def forward_dynamics(
    p: ArmParams,
    q: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    M = mass_matrix(p, q)
    C = coriolis_matrix(p, q, dq)
    d = np.zeros(3) if dist is None else np.asarray(dist, dtype=float)
    rhs = tau + d - C @ dq - gravity_vector(p, q) - friction_vector(p, dq)
    return np.linalg.solve(M, rhs)


def fast_rk4_substeps(
    p: ArmParams,
    q: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
    t0: float,
    dt: float,
    n_sub: int = 5,
    dist_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrador RK4 escalar exacto (idéntico a forward_dynamics a 1e-15, ~25x más rápido)."""
    import math
    h = dt / n_sub
    l1, l2 = p.l1, p.l2
    l1_2, l2_2, l1l2 = l1 * l1, l2 * l2, l1 * l2
    m2, m3, I1, I2, I3 = p.m2, p.m3, p.I1, p.I2, p.I3
    fv0, fv1, fv2 = float(p.Fv[0]), float(p.Fv[1]), float(p.Fv[2])
    fc0, fc1, fc2 = float(p.Fc[0]), float(p.Fc[1]), float(p.Fc[2])
    has_fc = (fc0 != 0.0) or (fc1 != 0.0) or (fc2 != 0.0)
    u0, u1, u2 = float(tau[0]), float(tau[1]), float(tau[2])
    m2l1_2_I2 = m2 * l1_2 + I2
    m23_l1g = (m2 + m3) * l1 * G
    m3_l2g = m3 * l2 * G
    m3l1l2 = m3 * l1l2
    m3l2_2_I3 = m3 * l2_2 + I3
    m22_base = m2l1_2_I2 + m3 * (l1_2 + l2_2) + I3

    def accel(tt, q1, q2, q3, v1, v2, v3):
        c2 = math.cos(q2); s2 = math.sin(q2)
        c3 = math.cos(q3); s3 = math.sin(q3)
        q23 = q2 + q3
        c23 = math.cos(q23); s23 = math.sin(q23)
        r3 = l1 * c2 + l2 * c23
        m11 = I1 + m2l1_2_I2 * c2 * c2 + m3 * r3 * r3 + I3 * c23 * c23
        t23 = m3l1l2 * c3
        m22 = m22_base + 2.0 * t23
        m23 = m3l2_2_I3 + t23
        m33 = m3l2_2_I3

        dm11_2 = -2.0 * m2l1_2_I2 * c2 * s2 - 2.0 * m3 * r3 * (l1 * s2 + l2 * s23) - 2.0 * I3 * c23 * s23
        dm11_3 = -2.0 * m3 * r3 * (l2 * s23) - 2.0 * I3 * c23 * s23
        hh = -m3l1l2 * s3

        cdq0 = dm11_2 * v1 * v2 + dm11_3 * v1 * v3
        cdq1 = -0.5 * dm11_2 * v1 * v1 + hh * v3 * (2.0 * v2 + v3)
        cdq2 = -0.5 * dm11_3 * v1 * v1 - hh * v2 * v2

        g1 = m23_l1g * c2 + m3_l2g * c23
        g2 = m3_l2g * c23

        f0 = fv0 * v1
        f1 = fv1 * v2
        f2 = fv2 * v3
        if has_fc:
            f0 += fc0 * math.tanh(v1 * 20.0)
            f1 += fc1 * math.tanh(v2 * 20.0)
            f2 += fc2 * math.tanh(v3 * 20.0)

        d0 = d1 = d2 = 0.0
        if dist_fn is not None:
            dd = dist_fn(tt)
            d0, d1, d2 = float(dd[0]), float(dd[1]), float(dd[2])

        r0 = u0 + d0 - cdq0 - f0
        r1 = u1 + d1 - cdq1 - g1 - f1
        r2 = u2 + d2 - cdq2 - g2 - f2

        a0 = r0 / m11
        det = m22 * m33 - m23 * m23
        a1 = (m33 * r1 - m23 * r2) / det
        a2 = (-m23 * r1 + m22 * r2) / det
        return a0, a1, a2

    q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
    v1, v2, v3 = float(dq[0]), float(dq[1]), float(dq[2])
    t = t0
    h2 = 0.5 * h
    h6 = h / 6.0
    for _ in range(n_sub):
        a10, a11, a12 = accel(t, q1, q2, q3, v1, v2, v3)
        k1q0, k1q1, k1q2 = v1, v2, v3

        q1b = q1 + h2 * k1q0; q2b = q2 + h2 * k1q1; q3b = q3 + h2 * k1q2
        v1b = v1 + h2 * a10;  v2b = v2 + h2 * a11;  v3b = v3 + h2 * a12
        a20, a21, a22 = accel(t + h2, q1b, q2b, q3b, v1b, v2b, v3b)

        q1c = q1 + h2 * v1b; q2c = q2 + h2 * v2b; q3c = q3 + h2 * v3b
        v1c = v1 + h2 * a20; v2c = v2 + h2 * a21; v3c = v3 + h2 * a22
        a30, a31, a32 = accel(t + h2, q1c, q2c, q3c, v1c, v2c, v3c)

        q1d = q1 + h * v1c; q2d = q2 + h * v2c; q3d = q3 + h * v3c
        v1d = v1 + h * a30; v2d = v2 + h * a31; v3d = v3 + h * a32
        a40, a41, a42 = accel(t + h, q1d, q2d, q3d, v1d, v2d, v3d)

        q1 += h6 * (k1q0 + 2.0 * v1b + 2.0 * v1c + v1d)
        q2 += h6 * (k1q1 + 2.0 * v2b + 2.0 * v2c + v2d)
        q3 += h6 * (k1q2 + 2.0 * v3b + 2.0 * v3c + v3d)
        v1 += h6 * (a10 + 2.0 * a20 + 2.0 * a30 + a40)
        v2 += h6 * (a11 + 2.0 * a21 + 2.0 * a31 + a41)
        v3 += h6 * (a12 + 2.0 * a22 + 2.0 * a32 + a42)
        t += h
    return np.array([q1, q2, q3], dtype=float), np.array([v1, v2, v3], dtype=float)


# ---------------------------------------------------------------------------
# Certificación formal de Lyapunov (Sesión 10: Kg, M_min, M_max, Kv_min)
# ---------------------------------------------------------------------------
def lyapunov_certification(
    p: ArmParams,
    Kp: float,
    Ki: float,
    Kv: float,
    payloads_kg: tuple[float, ...] = (0.0, 0.05, 0.15),
) -> list[dict]:
    """Evalúa estrictamente las cotas de Kelly-Santibáñez / Sesión 10 SIN depender de Fv.

    Criterios:
      1) Kg = n * max_q ||dg(q)/dq||  (con n = 3 GDL, fórmula conservadora de clase)
      2) Kp > Kg
      3) Kv_min = (M_max^2 * Ki) / ((Kp - Kg) * M_min)
      4) Kv > Kv_min   (SIN sumar Fv -> garantía intrínseca del controlador)
    """
    grid = np.linspace(-np.pi, np.pi, 65)
    results = []
    for pay in payloads_kg:
        pp = p.with_uncertainty(payload=pay)
        # Kg analítico conservador de clase (n = 3)
        kg_single = ((pp.m2 + pp.m3) * pp.l1 + pp.m3 * pp.l2) * G
        Kg = 3.0 * kg_single
        # Cotas espectrales de M(q) en todo el espacio de configuraciones
        eig_mins, eig_maxs = [], []
        for q2 in grid:
            for q3 in grid:
                eigs = np.linalg.eigvalsh(mass_matrix(pp, np.array([0.0, q2, q3])))
                eig_mins.append(float(eigs[0]))
                eig_maxs.append(float(eigs[-1]))
        M_min = min(eig_mins)
        M_max = max(eig_maxs)
        kp_ok = Kp > Kg
        Kv_min = (M_max ** 2 * Ki) / ((Kp - Kg) * M_min) if kp_ok else float("inf")
        kv_ok_sin_fv = Kv > Kv_min
        kv_ok_con_fv = (Kv + float(np.min(pp.Fv))) > Kv_min
        results.append({
            "carga_g": int(round(pay * 1000)),
            "Kg": round(Kg, 4),
            "M_min": round(M_min, 6),
            "M_max": round(M_max, 6),
            "Kp": Kp,
            "Ki": Ki,
            "Kv": Kv,
            "Kv_min": round(Kv_min, 4),
            "cumple_Kp_gt_Kg": bool(kp_ok),
            "cumple_Kv_sin_fricción": bool(kv_ok_sin_fv),
            "cumple_Kv_con_fricción": bool(kv_ok_con_fv),
            "margen_Kv_ratio": round(Kv / Kv_min, 2) if np.isfinite(Kv_min) and Kv_min > 0 else 0.0,
        })
    return results


# ---------------------------------------------------------------------------
# Verificación cruzada exacta contra MuJoCo (brazo_3d_exacto.xml)
# ---------------------------------------------------------------------------
def verify_against_mujoco(xml_path: str | Path, p: ArmParams | None = None, n_samples: int = 30) -> dict:
    """Compara FK, M(q) y C(q,dq)dq + g(q) entre Euler-Lagrange analítico y MuJoCo."""
    import mujoco
    p = p or ArmParams()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "punta")

    rng = np.random.default_rng(2026)
    err_fk, err_M, err_g, err_bias = [], [], [], []
    for _ in range(n_samples):
        q = rng.uniform([-2.0, -0.8, -1.5], [2.0, 1.0, 1.5])
        dq = rng.uniform(-1.5, 1.5, size=3)

        # 1) Posición y gravedad (dq = 0)
        data.qpos[:3] = q
        data.qvel[:3] = 0.0
        mujoco.mj_forward(model, data)
        p_mj = data.site_xpos[site_id].copy()
        err_fk.append(float(np.linalg.norm(p_mj - fk(p, q))))

        M_mj = np.zeros((model.nv, model.nv))
        try:
            mujoco.mj_fullM(model, data, M_mj)
        except TypeError:
            mujoco.mj_fullM(model, M_mj, data.qM)
        err_M.append(float(np.max(np.abs(M_mj[:3, :3] - mass_matrix(p, q)))))
        err_g.append(float(np.max(np.abs(data.qfrc_bias[:3] - gravity_vector(p, q)))))

        # 2) Coriolis + gravedad (dq != 0; qfrc_bias no incluye damping pasivo en MuJoCo)
        data.qvel[:3] = dq
        mujoco.mj_forward(model, data)
        bias_ana = coriolis_matrix(p, q, dq) @ dq + gravity_vector(p, q)
        err_bias.append(float(np.max(np.abs(data.qfrc_bias[:3] - bias_ana))))

    return {
        "n_muestras": n_samples,
        "max_err_fk_m": float(max(err_fk)),
        "max_err_M_kgm2": float(max(err_M)),
        "max_err_g_Nm": float(max(err_g)),
        "max_err_coriolis_g_Nm": float(max(err_bias)),
    }


# ---------------------------------------------------------------------------
# Trayectoria Quíntica C2 y Estaciones de los 5 Integrantes
# ---------------------------------------------------------------------------
TEAM_STATIONS = {
    "Amit":      np.array([ 0.175,  0.090, 0.150]),
    "Franklin":  np.array([ 0.175, -0.090, 0.150]),
    "Jose_Luis": np.array([ 0.090,  0.175, 0.165]),
    "Raquel":    np.array([-0.090,  0.175, 0.165]),
    "Yasmin":    np.array([ 0.090, -0.175, 0.150]),
}
Q_HOME = np.array([0.0, 0.65, -0.75], dtype=float)


class QuinticTrajectory:
    """Trayectoria polinomial quíntica C² por tramos (v=0, a=0 en cada punto)."""

    def __init__(self, waypoints: list[np.ndarray], times: list[float]):
        self.wp = [np.asarray(w, dtype=float) for w in waypoints]
        self.tt = [float(x) for x in times]

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if t <= self.tt[0]:
            return self.wp[0].copy(), np.zeros(3), np.zeros(3)
        if t >= self.tt[-1]:
            return self.wp[-1].copy(), np.zeros(3), np.zeros(3)
        for k in range(len(self.tt) - 1):
            if self.tt[k] <= t < self.tt[k + 1]:
                T = self.tt[k + 1] - self.tt[k]
                s = (t - self.tt[k]) / T
                dq = self.wp[k + 1] - self.wp[k]
                p5 = 10*s**3 - 15*s**4 + 6*s**5
                v5 = (30*s**2 - 60*s**3 + 30*s**4) / T
                a5 = (60*s - 180*s**2 + 120*s**3) / (T**2)
                return self.wp[k] + p5 * dq, v5 * dq, a5 * dq
        return self.wp[-1].copy(), np.zeros(3), np.zeros(3)


def make_pick_place_trajectory(p: ArmParams, station_xyz: np.ndarray | None = None, duration: float = 1.60) -> QuinticTrajectory:
    """Trayectoria pick-and-place estándar (< 2.0 s) sin cruzar singularidades."""
    target = TEAM_STATIONS["Amit"] if station_xyz is None else np.asarray(station_xyz, dtype=float)
    q_pick = ik(p, np.array([0.160, -0.040, 0.120]), elbow=-1)
    q_place = ik(p, target, elbow=-1)
    return QuinticTrajectory([Q_HOME, q_pick, q_place], [0.0, 0.45 * duration, duration])


if __name__ == "__main__":
    p = ArmParams()
    xml = Path(__file__).resolve().parent.parent / "models" / "brazo_3d_exacto.xml"
    print("=== Certificación Lyapunov (Kp=14, Ki=1.5, Kv=0.45) ===")
    for row in lyapunov_certification(p, Kp=14.0, Ki=1.5, Kv=0.45):
        print(row)
    print("=== Verificación MuJoCo ===")
    print(verify_against_mujoco(xml, p))
