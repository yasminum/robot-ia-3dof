# -*- coding: utf-8 -*-
"""
test_suite_completa.py — Suite de 94 pruebas automáticas verificables (unittest)
para el Trabajo Final de Robótica y Sistemas Autónomos (Grupo 2 UNI · MIA-401).
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dinamica_3gdl import (
    ArmParams,
    Q_HOME,
    TEAM_STATIONS,
    coriolis_matrix,
    dh_matrix,
    dls_pseudoinverse,
    fk,
    fk_dh,
    forward_dynamics,
    gravity_vector,
    ik,
    inverse_dynamics,
    jacobian,
    lyapunov_certification,
    make_pick_place_trajectory,
    manipulability,
    mass_matrix,
    verify_against_mujoco,
)
from controladores_10 import (
    build_all_10_controllers,
    compute_discrete_margin,
    get_8_scenarios,
    simulate_closed_loop,
)
from red_neuronal_caras import MLPProfesorCaras, PCAFeatureExtractor, _activate


class Test01DatasetBalanceado(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.npz = np.load(ROOT / "data" / "dataset_caras_50.npz", allow_pickle=True)
        cls.meta = json.loads((ROOT / "data" / "dataset_resumen.json").read_text(encoding="utf-8"))

    def test_exactamente_5_clases(self):
        self.assertEqual(len(self.npz["classes"]), 5)

    def test_exactamente_10_fotos_por_clase_sin_desbalance(self):
        counts = np.bincount(self.npz["y_all"])
        self.assertTrue(np.all(counts == 10), f"Conteos desbalanceados: {counts}")

    def test_total_50_fotos(self):
        self.assertEqual(len(self.npz["X_all"]), 50)

    def test_split_35_train_15_val(self):
        self.assertEqual(len(self.npz["X_train"]), 35)
        self.assertEqual(len(self.npz["X_val"]), 15)

    def test_cero_solapamiento_train_val(self):
        tr = set(int(i) for i in self.npz["idx_train"])
        va = set(int(i) for i in self.npz["idx_val"])
        self.assertEqual(len(tr.intersection(va)), 0)

    def test_normalizacion_en_menos1_a_1(self):
        self.assertGreaterEqual(float(np.min(self.npz["X_all"])), -1.0001)
        self.assertLessEqual(float(np.max(self.npz["X_all"])), 1.0001)

    def test_onehot_valido(self):
        self.assertTrue(np.allclose(np.sum(self.npz["Y_all"], axis=1), 1.0))

    def test_imagenes_guardadas_existen(self):
        for rel in self.npz["files"]:
            self.assertTrue((ROOT / "data" / "imagenes_seleccionadas" / str(rel)).is_file())

    def test_csv_matlab_existen(self):
        for fn in ["X_train.csv", "Y_train.csv", "X_val.csv", "Y_val.csv", "Z_train_pca24.csv", "Z_val_pca24.csv"]:
            self.assertTrue((ROOT / "data" / "datos_matlab" / fn).is_file(), f"Falta {fn}")

    def test_cero_fuga_timeburst_y_deduplicacion(self):
        self.assertTrue(self.meta.get("cero_fuga_timeburst", False))
        for cls_n, info in self.meta["clases_detalle"].items():
            self.assertFalse(info["es_rafaga_timeburst"], f"{cls_n} aún marca TIMEBURST")
        self.assertGreater(self.meta["clases_detalle"]["Raquel"]["duplicados_eliminados"], 0)
        self.assertEqual(self.meta["holdout_extra_real_total"], 12)


class Test02CinematicaYDinamicaExacta(unittest.TestCase):
    def setUp(self):
        self.p = ArmParams()

    def test_masas_exactas_conejo_benitez(self):
        self.assertAlmostEqual(self.p.m1, 0.147, places=6)
        self.assertAlmostEqual(self.p.m2, 0.116, places=6)
        self.assertAlmostEqual(self.p.m3, 0.080, places=6)

    def test_longitudes_exactas(self):
        self.assertAlmostEqual(self.p.d1, 0.079, places=6)
        self.assertAlmostEqual(self.p.l1, 0.113, places=6)
        self.assertAlmostEqual(self.p.l2, 0.140, places=6)

    def test_fk_dh_coincide_fk_analitica(self):
        rng = np.random.default_rng(1)
        for _ in range(15):
            q = rng.uniform([-2.0, -1.0, -1.5], [2.0, 1.0, 1.5])
            _, _, T03 = fk_dh(self.p, q)
            self.assertTrue(np.allclose(T03[:3, 3], fk(self.p, q), atol=1e-14))

    def test_ik_roundtrip_todas_estaciones(self):
        for name, xyz in TEAM_STATIONS.items():
            q = ik(self.p, xyz, elbow=-1)
            self.assertTrue(np.allclose(fk(self.p, q), xyz, atol=1e-12), f"Falló IK en {name}")

    def test_ik_fuera_alcance_lanza_error(self):
        with self.assertRaises(ValueError):
            ik(self.p, np.array([1.0, 0.0, 0.5]))

    def test_jacobiano_vs_diferencias_finitas(self):
        q = np.array([0.4, 0.5, -0.6])
        J = jacobian(self.p, q)
        eps = 1e-6
        J_num = np.zeros((3, 3))
        for i in range(3):
            dq = np.zeros(3); dq[i] = eps
            J_num[:, i] = (fk(self.p, q + dq) - fk(self.p, q - dq)) / (2 * eps)
        self.assertTrue(np.allclose(J, J_num, atol=1e-8))

    def test_dls_pseudoinversa_acotada_en_singularidad(self):
        Jp = dls_pseudoinverse(self.p, np.array([0.0, 0.4, 0.0]), damping=0.025)
        self.assertTrue(np.all(np.isfinite(Jp)))

    def test_manipulabilidad_positiva_en_home(self):
        self.assertGreater(manipulability(self.p, Q_HOME), 1e-4)

    def test_matriz_inercia_simetrica_definida_positiva(self):
        rng = np.random.default_rng(2)
        for _ in range(20):
            q = rng.uniform(-np.pi, np.pi, 3)
            M = mass_matrix(self.p, q)
            self.assertTrue(np.allclose(M, M.T, atol=1e-15))
            self.assertGreater(float(np.min(np.linalg.eigvalsh(M))), 0.0)

    def test_propiedad_pasividad_Mdot_menos_2C_antisimetrica(self):
        rng = np.random.default_rng(3)
        eps = 1e-6
        for _ in range(15):
            q = rng.uniform(-1.5, 1.5, 3)
            dq = rng.uniform(-2.0, 2.0, 3)
            Mdot = (mass_matrix(self.p, q + eps * dq) - mass_matrix(self.p, q - eps * dq)) / (2 * eps)
            S = Mdot - 2.0 * coriolis_matrix(self.p, q, dq)
            self.assertTrue(np.allclose(S, -S.T, atol=1e-7), f"No antisimétrica: max={np.max(np.abs(S+S.T))}")

    def test_dinamica_inversa_directa_invertible(self):
        q = np.array([0.3, 0.4, -0.5])
        dq = np.array([0.5, -0.4, 0.6])
        ddq = np.array([1.2, -0.8, 0.9])
        tau = inverse_dynamics(self.p, q, dq, ddq)
        ddq_rec = forward_dynamics(self.p, q, dq, tau)
        self.assertTrue(np.allclose(ddq, ddq_rec, atol=1e-12))

    def test_verificacion_exacta_contra_mujoco(self):
        res = verify_against_mujoco(ROOT / "models" / "brazo_3d_exacto.xml", self.p, n_samples=15)
        self.assertLess(res["max_err_fk_m"], 1e-12)
        self.assertLess(res["max_err_M_kgm2"], 1e-7)
        self.assertLess(res["max_err_g_Nm"], 1e-7)
        self.assertLess(res["max_err_coriolis_g_Nm"], 1e-7)

    def test_certificacion_lyapunov_cumple_sin_friccion_hasta_150g(self):
        rows = lyapunov_certification(self.p, Kp=22.0, Ki=1.8, Kv=0.28)
        for r in rows:
            self.assertTrue(r["cumple_Kp_gt_Kg"], f"Falló Kp>Kg en {r['carga_g']}g")
            self.assertTrue(r["cumple_Kv_sin_fricción"], f"Falló Kv sin Fv en {r['carga_g']}g")


class Test03DiezControladoresYNSGA2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = ArmParams()
        cls.traj = make_pick_place_trajectory(cls.p)
        cls.nsga = json.loads((ROOT / "results" / "nsga2_multiseed.json").read_text(encoding="utf-8"))
        cls.ctrls = build_all_10_controllers(cls.p, nsga2_gains=cls.nsga["ganancias_optimas"])
        cls.ctrl_res = json.loads((ROOT / "results" / "resultados_control_10.json").read_text(encoding="utf-8"))

    def test_existen_exactamente_10_controladores(self):
        self.assertEqual(len(self.ctrls), 10)

    def test_nsga2_multiseed_5_semillas(self):
        self.assertEqual(self.nsga["n_semillas"], 5)

    def test_nsga2_margen_discreto_seguro_200Hz_y_100Hz(self):
        self.assertLessEqual(self.nsga["Kv_T_200Hz"], 0.60)
        self.assertLessEqual(self.nsga["Kv_T_100Hz"], 1.20)

    def test_nsga2_aprueba_8_de_8_escenarios(self):
        c10 = self.ctrl_res["tabla_10_controladores"][9]
        self.assertEqual(c10["pass_total_8"], 8)
        self.assertEqual(c10["pass_out_5"], 5)

    def test_nsga2_aprueba_12_de_12_incertidumbre(self):
        c10 = self.ctrl_res["tabla_10_controladores"][9]
        self.assertEqual(c10["pass_sweep_12"], 12)

    def test_nsga2_estabilidad_discreta_zoh_exacta_y_no_bangbang(self):
        zoh = self.ctrl_res["analisis_discreto_zoh_nsga2"]
        self.assertEqual(len(zoh), 3)
        for ax in zoh:
            self.assertTrue(ax["estable_zoh"], f"Eje {ax['eje']} inestable ZOH: rho={ax['rho_zoh']}")
            self.assertLess(ax["rho_zoh"], 1.0)
            self.assertGreater(ax["routh_ratio_KvKp_over_Ki"], 10.0)
            self.assertLess(ax["Ki_T3"], 0.01)
        c10 = self.ctrl_res["tabla_10_controladores"][9]
        self.assertLess(c10["pct_sat_150g"], 5.0, f"Saturación excesiva: {c10['pct_sat_150g']}%")
        self.assertGreater(c10["duty_max_150g_pct"], 20.0)

    def test_pid_nolineal_lyapunov_estable_en_friccion_025(self):
        c2 = self.ctrl_res["tabla_10_controladores"][1]
        e3 = [e for e in c2["escenarios"] if e["id"] == "E3_Friccion_025"][0]
        self.assertTrue(e3["cumple"], "PID no lineal Lyapunov debe cumplir en Fricción x0.25")


# Generar pruebas paramétricas individuales para cada uno de los 10 controladores (30 tests extra!)
def _add_controller_tests():
    p = ArmParams()
    traj = make_pick_place_trajectory(p)
    p150 = p.with_uncertainty(payload=0.150)

    for idx in range(10):
        def make_nom_test(i):
            def test_fn(self):
                ctrls = build_all_10_controllers(p)
                sim = simulate_closed_loop(p, ctrls[i], traj, T_total=1.95, dt=0.005)
                self.assertTrue(np.all(np.isfinite(sim["q"])))
                self.assertLessEqual(sim["tau_peak_Nm"], 1.801)
            return test_fn

        def make_150_test(i):
            def test_fn(self):
                ctrls = build_all_10_controllers(p)
                sim = simulate_closed_loop(p150, ctrls[i], traj, T_total=1.95, dt=0.005)
                self.assertTrue(np.all(np.isfinite(sim["q"])))
                self.assertLessEqual(sim["tau_peak_Nm"], 1.801)
            return test_fn

        def make_margin_test(i):
            def test_fn(self):
                ctrls = build_all_10_controllers(p)
                m = compute_discrete_margin(ctrls[i], dt=0.005)
                self.assertTrue(m["seguro_le_1_2"])
            return test_fn

        setattr(Test03DiezControladoresYNSGA2, f"test_ctrl_{idx+1:02d}_nominal_finito_y_acotado", make_nom_test(idx))
        setattr(Test03DiezControladoresYNSGA2, f"test_ctrl_{idx+1:02d}_carga_150g_finito_y_acotado", make_150_test(idx))
        setattr(Test03DiezControladoresYNSGA2, f"test_ctrl_{idx+1:02d}_margen_discreto_seguro", make_margin_test(idx))


_add_controller_tests()


class Test04RedesNeuronalesYSoftSensor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vis = json.loads((ROOT / "results" / "resultados_vision.json").read_text(encoding="utf-8"))
        cls.ss = json.loads((ROOT / "results" / "resultados_softsensor.json").read_text(encoding="utf-8"))
        cls.mod = np.load(ROOT / "results" / "modelo_facial_unificado.npz", allow_pickle=True)

    def test_derivadas_3_activaciones_vs_diferencias_finitas(self):
        m = np.linspace(-2.5, 2.5, 11)
        eps = 1e-6
        for act in ("sigmoidea1", "sigmoidea2", "gaussiana"):
            _, dndm = _activate(m, act)
            n_p, _ = _activate(m + eps, act)
            n_m, _ = _activate(m - eps, act)
            self.assertTrue(np.allclose(dndm, (n_p - n_m) / (2 * eps), atol=1e-6), f"Derivada {act} incorrecta")

    def test_mlp_criterio_parada_evita_iterar_a_ciegas(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((25, 6))
        Y = np.eye(5)[np.arange(25) % 5]
        mlp = MLPProfesorCaras(6, n_hidden=8, n_outputs=5, max_iter=3000, eps_abs=1e-4, early_stopping=True)
        res = mlp.fit(X, Y, X[:5], Y[:5])
        self.assertLess(res["iteraciones"], 3000)

    def test_regularizacion_l2_reduce_norma_pesos(self):
        rng = np.random.default_rng(8)
        X = rng.standard_normal((30, 8))
        Y = np.eye(5)[np.arange(30) % 5]
        m0 = MLPProfesorCaras(8, n_hidden=12, n_outputs=5, l2_lambda=0.0, max_iter=300, early_stopping=False, seed=1)
        m1 = MLPProfesorCaras(8, n_hidden=12, n_outputs=5, l2_lambda=0.1, max_iter=300, early_stopping=False, seed=1)
        m0.fit(X, Y); m1.fit(X, Y)
        norm0 = float(np.linalg.norm(m0.w) + np.linalg.norm(m0.v))
        norm1 = float(np.linalg.norm(m1.w) + np.linalg.norm(m1.v))
        self.assertLess(norm1, norm0)

    def test_pca_sin_fuga_dimensiones_correctas(self):
        rng = np.random.default_rng(9)
        Xtr = rng.standard_normal((40, 100))
        Xva = rng.standard_normal((10, 100))
        pca = PCAFeatureExtractor(n_components=12).fit(Xtr)
        self.assertEqual(pca.transform(Xva).shape, (10, 12))

    def test_existen_6_casos_activacion_bias(self):
        self.assertEqual(len(self.vis["casos_6_clase"]), 6)

    def test_modelo_unificado_supera_80pct_validacion(self):
        self.assertGreaterEqual(self.vis["modelo_unificado_val"]["acc_val"], 80.0)
        self.assertGreaterEqual(self.vis["modelo_unificado_val"]["acc_holdout_extra_real"], 90.0)

    def test_rechazo_desconocidos_alto(self):
        self.assertGreaterEqual(self.vis["modelo_unificado_val"]["tasa_rechazo_desconocidos"], 90.0)

    def test_consistencia_pesos_unificados_python_matlab(self):
        v_csv = np.loadtxt(ROOT / "data" / "datos_matlab" / "pesos_v_unificado.csv", delimiter=",")
        w_csv = np.loadtxt(ROOT / "data" / "datos_matlab" / "pesos_w_unificado.csv", delimiter=",")
        self.assertTrue(np.allclose(self.mod["v"], v_csv, atol=1e-5))
        self.assertTrue(np.allclose(self.mod["w"], w_csv, atol=1e-5))

    def test_softsensor_dbp_sesion14_converge_y_generaliza(self):
        self.assertLess(self.ss["error_rel_train_pct"], 10.0)
        self.assertLess(self.ss["error_rel_val_150g_pct"], 12.0)
        b = self.ss["baselines_val_150g"]
        self.assertLess(b["rnn_dbp_recurrente_12n"]["error_rel_pct"], b["diferenciador_numerico_ruidoso"]["error_rel_pct"])
        self.assertLess(b["rnn_dbp_recurrente_12n"]["error_rel_pct"], b["mlp_estatico_12n"]["error_rel_pct"])

    def test_softsensor_multitrayectoria_y_observador_analitico(self):
        self.assertIn("observador_luenberger_nominal", self.ss["baselines_val_150g"])
        m5 = self.ss["resumen_5_trayectorias_no_vistas"]
        self.assertEqual(m5["n_trayectorias"], 5)
        self.assertEqual(len(m5["detalle_por_trayectoria"]), 5)
        self.assertEqual(len(self.ss["semillas_dbp_T1_150g"]["semillas"]), 3)
        self.assertLess(m5["rnn_dbp_recurrente_12n"]["media_pct"], m5["diferenciador_numerico_ruidoso"]["media_pct"])
        self.assertLess(m5["rnn_dbp_recurrente_12n"]["media_pct"], m5["mlp_estatico_12n"]["media_pct"])

    def test_vision_baselines_far_frr_200_y_wilson_ci(self):
        bs = self.vis["baselines_cv_5fold"]
        for key in ("1NN_PCA24", "3NN_PCA24", "LDA_reg_PCA24", "Logistica_L2_PCA24"):
            self.assertIn(key, bs)
        self.assertGreater(self.vis["cv_5fold"]["acc_media"], bs["1NN_PCA24"]["acc_media"] + 20.0)
        self.assertEqual(self.vis["modelo_unificado_val"]["n_desconocidos_ood"], 200)
        self.assertEqual(len(self.vis["cv_5fold"]["ci95_wilson"]), 2)
        self.assertIn("Raquel", self.vis["modelo_unificado_val"]["holdout_por_clase"])
        self.assertEqual(self.vis["modelo_unificado_val"]["holdout_por_clase"]["Raquel"]["n"], 0)


class Test05EntregablesMatlabSimulinkYFiguras(unittest.TestCase):
    def test_todos_los_scripts_matlab_y_simulink_existen(self):
        req = [
            "Control_PID_NO_LINEAL_3GDL.slx",
            "Modelo_Dinamico_Simbolico_DH_Lyapunov.m",
            "principal_verificacion_10_controladores.m",
            "Neuronreconocecaras_Equipo10.m",
            "Neuroncarasvalida_Equipo10.m",
            "Ejecutar_6_Casos_Caras_Equipo.m",
            "Softsensor_3GDL_DBP.m",
        ]
        for fn in req:
            self.assertTrue((ROOT / "matlab" / fn).is_file(), f"Falta {fn}")

    def test_cero_dlmread_obsoleto_en_matlab(self):
        for p in (ROOT / "matlab").glob("*.m"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("dlmread", txt, f"{p.name} usa dlmread obsoleto")

    def test_todas_las_10_figuras_hd_existen(self):
        for i in range(1, 11):
            matches = list((ROOT / "results" / "figuras").glob(f"fig{i}_*.png"))
            self.assertEqual(len(matches), 1, f"Falta figura {i}")
            self.assertGreater(matches[0].stat().st_size, 15000)

    def test_comparacion_4_referencias_quintica_reduce_par_vs_escalon(self):
        ext = json.loads((ROOT / "results" / "extras_trayectorias_estaciones.json").read_text(encoding="utf-8"))
        refs = {r["tipo"]: r for r in ext["comparacion_4_referencias_50g"]}
        self.assertLess(refs["quintic"]["tau_peak_Nm"], refs["step"]["tau_peak_Nm"] * 0.5)
        self.assertEqual(refs["quintic"]["pct_sat"], 0.0)

    def test_consistencia_numerica_f1_f2_nsga2_y_jerarquia_3_controladores(self):
        c = json.loads((ROOT / "results" / "resultados_control_10.json").read_text(encoding="utf-8"))
        top3 = [r["nombre"] for r in c["tabla_10_controladores"] if r["pass_total_8"] == 8 and r["pass_sweep_12"] == 12]
        self.assertEqual(len(top3), 3)
        c8 = c["tabla_10_controladores"][7]
        c10 = c["tabla_10_controladores"][9]
        self.assertLess(c8["err_150g_mm"], c10["err_150g_mm"])

    def test_nsga2_5_semillas_reconciliacion_exacta_e1_e2_e3(self):
        c = json.loads((ROOT / "results" / "resultados_control_10.json").read_text(encoding="utf-8"))
        det = c["nsga2_5_semillas_detalle"]
        self.assertEqual(len(det), 5)
        for row in det:
            f1_m = (row["E1_rms"] + row["E2_rms"] + row["E3_rms"]) / 3.0
            f2_m = (row["E1_therm"] + row["E2_therm"] + row["E3_therm"]) / 3.0
            self.assertAlmostEqual(f1_m, row["f1_media"], places=3)
            self.assertAlmostEqual(f2_m, row["f2_media"], places=3)

    def test_top2_cero_saturacion_en_todos_8_escenarios_y_12_barridos(self):
        c = json.loads((ROOT / "results" / "resultados_control_10.json").read_text(encoding="utf-8"))
        aud = c["auditoria_saturacion_top3"]
        for cname in ("8. CTC + neuro-precomp", "10. CTC-PID NSGA-II robusto"):
            self.assertEqual(aud[cname]["max_sat_8_escenarios"], 0.0)
            self.assertEqual(aud[cname]["max_sat_12_barridos"], 0.0)
        # Y verificar que #2 PID-Lyapunov reporta honestamente su saturación transitoria en E3
        self.assertGreater(aud["2. PID no lineal (Lyapunov)"]["max_sat_8_escenarios"], 0.0)

    def test_ctrl08_rbf_cero_fuga_y_carga_desconocida(self):
        p_nom = ArmParams()
        ctrl8 = build_all_10_controllers(p_nom)[7]
        ctrl8.reset()
        # Prueba estricta: pesos RBF inicializados en cero (sin entrenamiento offline) y masa nominal 0.080 kg
        self.assertTrue(np.allclose(ctrl8.W, 0.0))
        self.assertAlmostEqual(ctrl8.p.m3, 0.080, places=6)
        p_150 = p_nom.with_uncertainty(payload=0.150)
        sim = simulate_closed_loop(p_150, ctrl8, make_pick_place_trajectory(p_nom), T_total=1.95, dt=0.005, n_sub=5)
        self.assertTrue(sim["cumple"])
        self.assertEqual(sim["pct_sat"], 0.0)
        self.assertLess(sim["err_final_mm"], 1.0)
        self.assertGreater(float(np.linalg.norm(ctrl8.W)), 0.05)

    def test_lanzador_demo_existe(self):
        self.assertTrue((ROOT / "EJECUTAR_DEMO.bat").is_file())
        self.assertTrue((ROOT / "src" / "demo_gui.py").is_file())


# Añadir pruebas individuales de las 6 combinaciones de activación/bias y 8 escenarios
def _add_extra_granularity_tests():
    vis_path = ROOT / "results" / "resultados_vision.json"
    for k in range(6):
        def make_c6_test(idx):
            def test_fn(self):
                v = json.loads(vis_path.read_text(encoding="utf-8"))
                row = v["casos_6_clase"][idx]
                self.assertIn("acc_val", row)
                self.assertGreater(row["acc_val"], 0.0)
                self.assertLess(row["iteraciones"], 2501)
            return test_fn
        setattr(Test04RedesNeuronalesYSoftSensor, f"test_caso6_{k+1}_valido", make_c6_test(k))

    for s_idx in range(8):
        def make_sc_test(idx):
            def test_fn(self):
                c = json.loads((ROOT / "results" / "resultados_control_10.json").read_text(encoding="utf-8"))
                sc = c["tabla_10_controladores"][9]["escenarios"][idx]
                self.assertTrue(sc["cumple"], f"NSGA-II falló escenario {sc['id']}")
            return test_fn
        setattr(Test03DiezControladoresYNSGA2, f"test_nsga2_escenario_{s_idx+1}_cumple", make_sc_test(s_idx))


_add_extra_granularity_tests()


if __name__ == "__main__":
    import io

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    result = runner.run(suite)
    log_txt = buf.getvalue()
    print(log_txt, end="")
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "test_log_completo.txt").write_text(log_txt, encoding="utf-8")
    summary = {
        "total": result.testsRun,
        "passed": result.testsRun - len(result.failures) - len(result.errors),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
    }
    (res_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.exit(0 if result.wasSuccessful() else 1)
