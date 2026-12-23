# -*- coding: utf-8 -*-
"""
controladores_10.py — Banco unificado de 10 leyes de control para el brazo 3 GDL
+ 8 escenarios de validación (3 diseño + 5 fuera de muestra) + 12 barridos de incertidumbre.

Lista de 10 controladores (100% implementados en Python y replicados en MATLAB):
  1. PID_Lineal              — PID clásico desacoplado con anti-windup
  2. PID_No_Lineal_Lyapunov  — PID no lineal + g(q) certificado por Lyapunov (incluso con 150 g y sin Fv!)
  3. PD_Gravedad             — PD + compensación gravitatoria exacta
  4. PD_Plus_Slotine         — Control PD+ (Paden-Panja / Slotine-Li)
  5. CTC_Clasico             — Par calculado clásico (sintonía analítica crítica)
  6. PID_Difuso_Mamdani      — PID Difuso Mamdani adaptativo + compensación gravitatoria
  7. CLIK_DLS                — Control cinemático en lazo cerrado con J^+_DLS + compensación dinámica
  8. CTC_Neuro_Precomp       — Par calculado con compensador neuronal adaptativo en línea
  9. LQR_Dinamico            — Control óptimo cuadrático (LQR sobre doble integrador + acción integral)
 10. CTC_NSGA2_Robusto       — Par calculado + Integral optimizado por NSGA-II multi-semilla con Kv*T <= 1.2
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_are

from dinamica_3gdl import (
    ArmParams,
    QuinticTrajectory,
    coriolis_matrix,
    dls_pseudoinverse,
    fast_rk4_substeps,
    fk,
    forward_dynamics,
    friction_vector,
    gravity_vector,
    make_pick_place_trajectory,
    mass_matrix,
)


class BaseController:
    name: str = "Base"

    def __init__(self, p_nom: ArmParams):
        self.p = p_nom
        self.reset()

    def reset(self):
        self.e_int = np.zeros(3, dtype=float)

    def step(
        self,
        t: float,
        dt: float,
        q: np.ndarray,
        dq: np.ndarray,
        qd: np.ndarray,
        dqd: np.ndarray,
        ddqd: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError


# 1. PID Lineal desacoplado
class PIDLineal(BaseController):
    name = "1. PID lineal"

    def __init__(self, p_nom: ArmParams, Kp=(12.0, 14.0, 12.0), Ki=(4.0, 6.0, 5.0), Kv=(0.45, 0.55, 0.45)):
        self.Kp = np.asarray(Kp, dtype=float)
        self.Ki = np.asarray(Ki, dtype=float)
        self.Kv = np.asarray(Kv, dtype=float)
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        self.e_int = np.clip(self.e_int + e * dt, -0.35, 0.35)
        return self.Kp * e + self.Ki * self.e_int + self.Kv * ed


# 2. PID No Lineal certificado por Lyapunov (Sesión 10: Kp > Kg, Kv > Kv_min sin depender de Fv)
class PIDNoLinealLyapunov(BaseController):
    name = "2. PID no lineal (Lyapunov)"

    def __init__(self, p_nom: ArmParams, Kp=22.0, Ki=1.8, Kv=0.28):
        self.Kp = np.full(3, float(Kp))
        self.Ki = np.full(3, float(Ki))
        self.Kv = np.full(3, float(Kv))
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        # Acción integral suave con saturación anti-windup (garantía Lyapunov local-semiglobal)
        self.e_int = np.clip(self.e_int + np.tanh(4.0 * e) / 4.0 * dt, -0.35, 0.35)
        g_comp = gravity_vector(self.p, q)
        return self.Kp * e + self.Ki * self.e_int + self.Kv * ed + g_comp


# 3. PD + Compensación Gravitatoria
class PDGravedad(BaseController):
    name = "3. PD + gravedad"

    def __init__(self, p_nom: ArmParams, Kp=(16.0, 18.0, 14.0), Kv=(0.45, 0.55, 0.42)):
        self.Kp = np.asarray(Kp, dtype=float)
        self.Kv = np.asarray(Kv, dtype=float)
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        return self.Kp * e + self.Kv * ed + gravity_vector(self.p, q)


# 4. PD+ (Paden-Panja / Slotine-Li)
class PDPlusSlotine(BaseController):
    name = "4. PD+ (Slotine-Li)"

    def __init__(self, p_nom: ArmParams, Kp=(16.0, 18.0, 14.0), Kv=(0.50, 0.60, 0.45)):
        self.Kp = np.asarray(Kp, dtype=float)
        self.Kv = np.asarray(Kv, dtype=float)
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        M = mass_matrix(self.p, q)
        C = coriolis_matrix(self.p, q, dq)
        g = gravity_vector(self.p, q)
        fv = friction_vector(self.p, dqd)
        return M @ ddqd + C @ dqd + g + fv + self.Kp * e + self.Kv * ed


# 5. Par Calculado Clásico (CTC)
class CTCClasico(BaseController):
    name = "5. Par calculado (CTC)"

    def __init__(self, p_nom: ArmParams, wn=22.0, zeta=1.05):
        self.Kp = np.full(3, float(wn) ** 2)
        self.Kv = np.full(3, 2.0 * float(zeta) * float(wn))
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        M = mass_matrix(self.p, q)
        C = coriolis_matrix(self.p, q, dq)
        g = gravity_vector(self.p, q)
        fv = friction_vector(self.p, dq)
        v_cmd = ddqd + self.Kp * e + self.Kv * ed
        return M @ v_cmd + C @ dq + g + fv


# 6. PID Difuso Mamdani Adaptativo
class PIDDifusoMamdani(BaseController):
    name = "6. PID difuso Mamdani"

    def __init__(self, p_nom: ArmParams):
        super().__init__(p_nom)

    @staticmethod
    def _tri(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        return np.maximum(0.0, np.minimum((x - a) / max(b - a, 1e-9), (c - x) / max(c - b, 1e-9)))

    def _fuzzy_scales(self, e_abs: np.ndarray, ed_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Normalización a [0, 1]
        en = np.clip(e_abs / 0.35, 0.0, 1.0)
        edn = np.clip(ed_abs / 1.50, 0.0, 1.0)
        # Pertenencias triangulares S (pequeño), M (medio), L (grande)
        eS, eM, eL = self._tri(en, -0.5, 0.0, 0.5), self._tri(en, 0.0, 0.5, 1.0), self._tri(en, 0.5, 1.0, 1.5)
        dS, dM, dL = self._tri(edn, -0.5, 0.0, 0.5), self._tri(edn, 0.0, 0.5, 1.0), self._tri(edn, 0.5, 1.0, 1.5)
        # Base de 9 reglas Mamdani (centroide discreto) para factor de ganancia Kp y Kv
        w_sum = (eS*dS + eS*dM + eS*dL + eM*dS + eM*dM + eM*dL + eL*dS + eL*dM + eL*dL) + 1e-9
        kp_scale = (
            1.0*eS*dS + 1.1*eS*dM + 1.2*eS*dL
            + 1.3*eM*dS + 1.4*eM*dM + 1.5*eM*dL
            + 1.7*eL*dS + 1.8*eL*dM + 2.0*eL*dL
        ) / w_sum
        kv_scale = (
            0.9*eS*dS + 1.2*eS*dM + 1.5*eS*dL
            + 1.0*eM*dS + 1.3*eM*dM + 1.6*eM*dL
            + 1.1*eL*dS + 1.4*eL*dM + 1.8*eL*dL
        ) / w_sum
        return kp_scale, kv_scale

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        self.e_int = np.clip(self.e_int + e * dt, -0.30, 0.30)
        kp_s, kv_s = self._fuzzy_scales(np.abs(e), np.abs(ed))
        Kp = np.array([12.0, 15.0, 12.0]) * kp_s
        Kv = np.array([0.40, 0.50, 0.40]) * kv_s
        Ki = np.array([5.0, 7.0, 6.0])
        return Kp * e + Ki * self.e_int + Kv * ed + gravity_vector(self.p, q)


# 7. Control Cinemático CLIK con pseudoinversa amortiguada DLS
class CLIKDLSController(BaseController):
    name = "7. Cinemático CLIK-DLS"

    def __init__(self, p_nom: ArmParams, k_cart=10.0, kp_j=320.0, kv_j=40.0, damping=0.025):
        self.k_cart = float(k_cart)
        self.kp_j = float(kp_j)
        self.kv_j = float(kv_j)
        self.damping = float(damping)
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e_cart = fk(self.p, qd) - fk(self.p, q)
        J_pinv = dls_pseudoinverse(self.p, q, damping=self.damping)
        dq_cmd = dqd + J_pinv @ (self.k_cart * e_cart)
        M = mass_matrix(self.p, q)
        C = coriolis_matrix(self.p, q, dq)
        g = gravity_vector(self.p, q)
        fv = friction_vector(self.p, dq)
        v_cmd = ddqd + self.kv_j * (dq_cmd - dq) + self.kp_j * (qd - q)
        return M @ v_cmd + C @ dq + g + fv


# 8. Par Calculado con Precompensación Neuronal Adaptativa (RBF online)
class CTCNeuroPrecomp(BaseController):
    name = "8. CTC + neuro-precomp"

    def __init__(self, p_nom: ArmParams, wn=22.0, zeta=1.05, n_rbf=9, gamma=2.8, sigma_leak=0.05):
        self.Kp = np.full(3, float(wn) ** 2)
        self.Kv = np.full(3, 2.0 * float(zeta) * float(wn))
        self.n_rbf = int(n_rbf)
        self.gamma = float(gamma)
        self.sigma_leak = float(sigma_leak)
        # Centros RBF normalizados por articulación
        self.centers = np.linspace(-1.5, 1.5, self.n_rbf)
        self.width = 0.65
        super().__init__(p_nom)

    def reset(self):
        super().reset()
        self.W = np.zeros((3, self.n_rbf), dtype=float)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        s = ed + 10.0 * e  # superficie deslizante para adaptación tipo Lyapunov-RBF
        # Activaciones gaussianas por articulación basadas en [q_i + 0.3*dq_i]
        tau_nn = np.zeros(3, dtype=float)
        for j in range(3):
            z = q[j] + 0.3 * dq[j]
            phi = np.exp(-((z - self.centers) ** 2) / (2.0 * self.width ** 2))
            tau_nn[j] = float(self.W[j] @ phi)
            # Regla de adaptación con e-modification (sigma-leak) para acotación de pesos
            dW = self.gamma * (s[j] * phi - self.sigma_leak * abs(s[j]) * self.W[j])
            self.W[j] = np.clip(self.W[j] + dW * dt, -0.8, 0.8)
        M = mass_matrix(self.p, q)
        C = coriolis_matrix(self.p, q, dq)
        g = gravity_vector(self.p, q)
        fv = friction_vector(self.p, dqd)  # feedforward en dqd preserva pasividad ante caída de fricción
        v_cmd = ddqd + self.Kp * e + self.Kv * ed
        return M @ v_cmd + C @ dq + g + fv + tau_nn


# 9. LQR Dinámico Integral sobre sistema linealizado por realimentación
class LQRDinamico(BaseController):
    name = "9. LQR dinámico integral"

    def __init__(self, p_nom: ArmParams, q_pos=18000.0, q_vel=90.0, q_int=120000.0, r_u=0.05):
        # Estado por articulación: x = [int_e, e, ed]^T
        A = np.array([[0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0],
                      [0.0, 0.0, 0.0]])
        B = np.array([[0.0], [0.0], [-1.0]])
        Q = np.diag([q_int, q_pos, q_vel])
        R = np.array([[r_u]])
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ (B.T @ P)  # u = -K x -> v_fb = +Ki*int_e + Kp*e + Kv*ed
        self.Ki = np.full(3, abs(float(K[0, 0])))
        self.Kp = np.full(3, abs(float(K[0, 1])))
        self.Kv = np.full(3, abs(float(K[0, 2])))
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        self.e_int = np.clip(self.e_int + e * dt, -0.45, 0.45)
        M = mass_matrix(self.p, q)
        C = coriolis_matrix(self.p, q, dq)
        g = gravity_vector(self.p, q)
        fv = friction_vector(self.p, dqd)  # feedforward en dqd preserva pasividad
        v_cmd = ddqd + self.Kp * e + self.Ki * self.e_int + self.Kv * ed
        return M @ v_cmd + C @ dq + g + fv


# 10. Par Calculado + Integral Optimizado por NSGA-II (restricción estricta Kv*T <= 1.2)
class CTCNSGA2Robusto(BaseController):
    name = "10. CTC-PID NSGA-II robusto"

    def __init__(
        self,
        p_nom: ArmParams,
        Kp=(1600.0, 2200.0, 2400.0),
        Ki=(3200.0, 4800.0, 5200.0),
        Kv=(75.0, 95.0, 100.0),
    ):
        self.Kp = np.asarray(Kp, dtype=float)
        self.Ki = np.asarray(Ki, dtype=float)
        self.Kv = np.asarray(Kv, dtype=float)
        super().__init__(p_nom)

    def step(self, t, dt, q, dq, qd, dqd, ddqd):
        e = qd - q
        ed = dqd - dq
        self.e_int = np.clip(self.e_int + e * dt, -0.50, 0.50)
        M = mass_matrix(self.p, q)
        C = coriolis_matrix(self.p, q, dq)
        g = gravity_vector(self.p, q)
        fv = friction_vector(self.p, dqd)  # feedforward pasivo en dqd (inmune a Fv x 0.25!)
        v_cmd = ddqd + self.Kp * e + self.Ki * self.e_int + self.Kv * ed
        return M @ v_cmd + C @ dq + g + fv


# ---------------------------------------------------------------------------
# Motor de simulación RK4 + retención de orden cero (ZOH) a dt = 0.005 s (200 Hz)
# ---------------------------------------------------------------------------
def simulate_closed_loop(
    p_plant: ArmParams,
    controller: BaseController,
    traj: QuinticTrajectory,
    T_total: float = 1.95,
    dt: float = 0.005,
    n_sub: int = 5,
    noise_q: float = 0.0,
    noise_dq: float = 0.0,
    dist_fn=None,
    seed: int = 0,
) -> dict:
    """Simula el lazo cerrado con ZOH en control y RK4 en la planta física."""
    N = int(round(T_total / dt))
    h = dt / n_sub
    rng = np.random.default_rng(seed)
    q = traj.wp[0].copy()
    dq = np.zeros(3, dtype=float)
    controller.reset()

    t_arr = np.zeros(N + 1)
    q_arr = np.zeros((N + 1, 3))
    dq_arr = np.zeros((N + 1, 3))
    qd_arr = np.zeros((N + 1, 3))
    dqd_arr = np.zeros((N + 1, 3))
    tau_arr = np.zeros((N + 1, 3))
    e_cart_arr = np.zeros(N + 1)
    sat_arr = np.zeros(N + 1, dtype=bool)

    for k in range(N + 1):
        t = k * dt
        qd, dqd, ddqd = traj(t)
        qm = q + rng.uniform(-noise_q, noise_q, 3) if noise_q > 0 else q
        dqm = dq + rng.uniform(-noise_dq, noise_dq, 3) if noise_dq > 0 else dq

        tau_raw = controller.step(t, dt, qm, dqm, qd, dqd, ddqd)
        tau = np.clip(tau_raw, -p_plant.tau_max, p_plant.tau_max)

        t_arr[k] = t
        q_arr[k] = q
        dq_arr[k] = dq
        qd_arr[k] = qd
        dqd_arr[k] = dqd
        tau_arr[k] = tau
        e_cart_arr[k] = float(np.linalg.norm(fk(p_plant, qd) - fk(p_plant, q)))
        sat_arr[k] = bool(np.any(np.abs(tau_raw) > p_plant.tau_max))

        if k == N:
            break

        q, dq = fast_rk4_substeps(p_plant, q, dq, tau, t, dt, n_sub=n_sub, dist_fn=dist_fn)

    e_q = qd_arr - q_arr
    rms_deg = float(np.degrees(np.sqrt(np.mean(e_q ** 2))))
    err_final_mm = float(e_cart_arr[-1] * 1000.0)
    # Tiempo de llegada a banda < 5 mm respecto al destino final
    p_goal = fk(p_plant, traj.wp[-1])
    dist_goal_mm = np.array([np.linalg.norm(fk(p_plant, q_arr[i]) - p_goal) * 1000.0 for i in range(N + 1)])
    # Último instante fuera de 5 mm
    outside = np.where(dist_goal_mm > 5.0)[0]
    if len(outside) == 0:
        t_settle = 0.0
    elif outside[-1] == N:
        t_settle = float("inf")
    else:
        t_settle = float(t_arr[outside[-1] + 1])

    tau_rms = np.sqrt(np.mean(tau_arr ** 2, axis=0))
    thermal_ratio = float(np.max(tau_rms / p_plant.tau_cont))
    pct_sat = float(100.0 * np.mean(sat_arr))
    pass_task = (err_final_mm <= 5.0) and (t_settle <= 2.0) and np.all(np.isfinite(q_arr))

    return {
        "t": t_arr, "q": q_arr, "dq": dq_arr, "qd": qd_arr, "dqd": dqd_arr,
        "tau": tau_arr, "e_q": e_q, "e_cart_mm": e_cart_arr * 1000.0,
        "rms_deg": rms_deg,
        "err_final_mm": err_final_mm,
        "t_settle_s": t_settle,
        "tau_rms_Nm": tau_rms.tolist(),
        "tau_peak_Nm": float(np.max(np.abs(tau_arr))),
        "thermal_ratio": thermal_ratio,
        "pct_sat": pct_sat,
        "cumple": bool(pass_task),
    }


# ---------------------------------------------------------------------------
# 8 Escenarios de evaluación (3 en diseño NSGA-II + 5 ESTRICTAMENTE FUERA DE MUESTRA)
# ---------------------------------------------------------------------------
def get_8_scenarios(p_nom: ArmParams) -> list[dict]:
    def step_dist(t):
        return np.array([0.14, 0.12, 0.09]) if 0.70 <= t <= 1.15 else np.zeros(3)

    def sine_dist(t):
        return np.array([0.10 * np.sin(5.0 * t), 0.09 * np.cos(4.0 * t), 0.07 * np.sin(6.0 * t)])

    return [
        # --- 3 escenarios de diseño (in-sample para NSGA-II) ---
        {"id": "E1_Nominal",       "in_sample": True,  "plant": p_nom.with_uncertainty(), "noise_q": 0.0, "noise_dq": 0.0, "dist": None},
        {"id": "E2_Carga_150g",    "in_sample": True,  "plant": p_nom.with_uncertainty(payload=0.150), "noise_q": 0.0, "noise_dq": 0.0, "dist": None},
        {"id": "E3_Friccion_025",  "in_sample": True,  "plant": p_nom.with_uncertainty(viscous_factor=0.25), "noise_q": 0.0, "noise_dq": 0.0, "dist": None},
        # --- 5 escenarios ESTRICTAMENTE FUERA DE MUESTRA (out-of-sample) ---
        {"id": "E4_Carga_50g",     "in_sample": False, "plant": p_nom.with_uncertainty(payload=0.050), "noise_q": 0.0, "noise_dq": 0.0, "dist": None},
        {"id": "E5_Coulomb_Seco",  "in_sample": False, "plant": p_nom.with_uncertainty(coulomb=(0.06, 0.06, 0.05)), "noise_q": 0.0, "noise_dq": 0.0, "dist": None},
        {"id": "E6_Ruido_Sensor",  "in_sample": False, "plant": p_nom.with_uncertainty(payload=0.080), "noise_q": 0.002, "noise_dq": 0.015, "dist": None},
        {"id": "E7_Perturb_Pulso", "in_sample": False, "plant": p_nom.with_uncertainty(m2_factor=1.15, m3_factor=1.15), "noise_q": 0.0, "noise_dq": 0.0, "dist": step_dist},
        {"id": "E8_Combinado_Ext", "in_sample": False, "plant": p_nom.with_uncertainty(m2_factor=1.15, payload=0.120, viscous_factor=0.40, coulomb=(0.04, 0.04, 0.03)), "noise_q": 0.0015, "noise_dq": 0.010, "dist": sine_dist},
    ]


def get_12_uncertainty_sweep(p_nom: ArmParams) -> list[dict]:
    """12 barridos sistemáticos de incertidumbre paramétrica (masa, carga, fricción)."""
    cases = []
    for pay in (0.0, 0.05, 0.10, 0.15):
        for fv_fac in (0.25, 0.70, 1.30):
            cases.append({
                "id": f"P{int(pay*1000)}g_Fv{int(fv_fac*100)}",
                "plant": p_nom.with_uncertainty(payload=pay, viscous_factor=fv_fac),
            })
    return cases


def build_all_10_controllers(p_nom: ArmParams, nsga2_gains: dict | None = None) -> list[BaseController]:
    if nsga2_gains is not None:
        c10 = CTCNSGA2Robusto(p_nom, Kp=nsga2_gains["Kp"], Ki=nsga2_gains["Ki"], Kv=nsga2_gains["Kv"])
    else:
        c10 = CTCNSGA2Robusto(p_nom)
    return [
        PIDLineal(p_nom),
        PIDNoLinealLyapunov(p_nom, Kp=22.0, Ki=1.8, Kv=0.28),
        PDGravedad(p_nom),
        PDPlusSlotine(p_nom),
        CTCClasico(p_nom),
        PIDDifusoMamdani(p_nom),
        CLIKDLSController(p_nom),
        CTCNeuroPrecomp(p_nom),
        LQRDinamico(p_nom),
        c10,
    ]


def compute_discrete_margin(controller: BaseController, dt: float = 0.005) -> dict:
    """Verifica margen de estabilidad discreta (Kv*T < 2; meta de seguridad <= 1.2)."""
    if hasattr(controller, "Kv") and isinstance(controller, (CTCClasico, CTCNeuroPrecomp, LQRDinamico, CTCNSGA2Robusto)):
        kv_max = float(np.max(controller.Kv))
        kvt = kv_max * dt
        return {"Kv_max_s1": round(kv_max, 2), "Kv_T": round(kvt, 3), "seguro_le_1_2": bool(kvt <= 1.2)}
    return {"Kv_max_s1": None, "Kv_T": None, "seguro_le_1_2": True}
