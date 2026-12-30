# -*- coding: utf-8 -*-
"""
test_suite_completa.py — Suite de 118 pruebas automáticas verificables (unittest)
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


class Test06IntegracionSimulinkFuzzyDBP(unittest.TestCase):
    """Verificación estructural, XML y numérica del sistema integrado Simulink + Fuzzy + DBP."""

    @classmethod
    def setUpClass(cls):
        import zipfile
        import xml.etree.ElementTree as ET
        cls.zipfile = zipfile
        cls.ET = ET
        cls.mat_dir = ROOT / "matlab"
        cls.dm_dir = ROOT / "data" / "datos_matlab"
        cls.slx_int = cls.mat_dir / "Sistema_Integrado_3GDL_Simulink.slx"
        cls.slx_pid = cls.mat_dir / "Control_PID_NO_LINEAL_3GDL.slx"

    def test_archivos_simulink_integrados_existen(self):
        req = [
            "Sistema_Integrado_3GDL_Simulink.slx",
            "Construir_Simulink_3GDL_Integrado.m",
            "Ejecutar_Demo_Simulink_Integrado.m",
            "sim_cargar_config_3gdl.m",
            "f_reconocer_rostro_mlp.m",
            "f_fuzzy_supervisor_facial.m",
            "f_fuzzy_pid_mamdani_ganancias.m",
            "f_trayectoria_3gdl.m",
            "f_control_3gdl_simulink.m",
            "f_planta_3gdl_simulink.m",
            "f_error_cartesiano_dh.m",
            "f_cinematica_directa_dh.m",
            "f_ruido_encoder_dbp.m",
            "f_softsensor_dbp_paso.m",
            "Demo_Animacion_5_Rostros_Simulink.m",
            "Estacionamiento_Robot_Movil_Difuso.m",
            "LEEME_MATLAB_ONLINE.txt",
        ]
        for fn in req:
            self.assertTrue((self.mat_dir / fn).is_file(), f"Falta {fn}")

    def test_slx_integrado_xml_valido_y_cero_dependencias_externas(self):
        with self.zipfile.ZipFile(self.slx_int, "r") as z:
            names = z.namelist()
            self.assertIn("simulink/systems/system_root.xml", names)
            self.assertIn("simulink/configSet0.xml", names)
            for fn in names:
                if fn.endswith(".xml") or fn.endswith(".rels"):
                    self.ET.fromstring(z.read(fn))
            gi = self.ET.fromstring(z.read("simulink/graphicalInterface.xml"))
            ext_refs = [p.text for p in gi.findall("P") if p.attrib.get("Name") == "NumExternalFileReferences"]
            self.assertEqual(ext_refs, ["0"])
            cfg = z.read("simulink/configSet0.xml").decode("utf-8")
            self.assertIn('<P Name="SolverName">ode4</P>', cfg)
            self.assertIn('<P Name="FixedStep">0.001</P>', cfg)

    def test_slx_integrado_topologia_cero_solapamiento_y_cero_lazo_algebraico(self):
        with self.zipfile.ZipFile(self.slx_int, "r") as z:
            root = self.ET.fromstring(z.read("simulink/systems/system_root.xml"))
        blocks = root.findall("Block")
        self.assertEqual(len(blocks), 59)
        bmap = {}
        rects = []
        for b in blocks:
            sid = int(b.attrib["SID"])
            btype = b.attrib["BlockType"]
            pc = b.find("PortCounts")
            nin = int(pc.attrib.get("in", "0")) if pc is not None else 0
            nout = int(pc.attrib.get("out", "0")) if pc is not None else 0
            pos_txt = [p.text for p in b.findall("P") if p.attrib.get("Name") == "Position"][0]
            pos = [int(x.strip()) for x in pos_txt.strip("[]").split(",")]
            bmap[sid] = (b.attrib["Name"], btype, nin, nout)
            rects.append((b.attrib["Name"], pos))
        # Cero solapamiento entre bloques
        for i in range(len(rects)):
            x1a, y1a, x2a, y2a = rects[i][1]
            for j in range(i + 1, len(rects)):
                x1b, y1b, x2b, y2b = rects[j][1]
                overlap = not (x2a <= x1b or x2b <= x1a or y2a <= y1b or y2b <= y1a)
                self.assertFalse(overlap, f"Solapamiento: {rects[i][0]} y {rects[j][0]}")
        # Verificar conexiones y grafo sin ciclos algebraicos (cortando Integrator/UnitDelay)
        adj = {sid: [] for sid in bmap}
        used_in, used_out = set(), set()
        for ln in root.findall("Line"):
            src = [p.text for p in ln.findall("P") if p.attrib.get("Name") == "Src"][0]
            s_id, s_p = int(src.split("#")[0]), int(src.split(":")[1])
            used_out.add((s_id, s_p))
            dsts = [p.text for p in ln.findall("P") if p.attrib.get("Name") == "Dst"]
            for br in ln.findall("Branch"):
                dsts.extend([p.text for p in br.findall("P") if p.attrib.get("Name") == "Dst"])
            for dst in dsts:
                d_id, d_p = int(dst.split("#")[0]), int(dst.split(":")[1])
                used_in.add((d_id, d_p))
                if bmap[s_id][1] not in ("Integrator", "UnitDelay"):
                    adj[s_id].append(d_id)
        for sid, (nm, _, nin, nout) in bmap.items():
            for p in range(1, nin + 1):
                self.assertIn((sid, p), used_in, f"Entrada sin conectar: {nm}#{p}")
            for p in range(1, nout + 1):
                self.assertIn((sid, p), used_out, f"Salida sin conectar: {nm}#{p}")
        vis = {}
        def has_cycle(u):
            vis[u] = 1
            for nxt in adj[u]:
                if vis.get(nxt, 0) == 1 or (vis.get(nxt, 0) == 0 and has_cycle(nxt)):
                    return True
            vis[u] = 2
            return False
        for sid in bmap:
            if vis.get(sid, 0) == 0:
                self.assertFalse(has_cycle(sid), "Lazo algebraico detectado en el modelo Simulink")

    def test_slx_pid_3gdl_actualizado_con_ganancias_lyapunov(self):
        with self.zipfile.ZipFile(self.slx_pid, "r") as z:
            for fn in z.namelist():
                if fn.endswith(".xml") or fn.endswith(".rels"):
                    self.ET.fromstring(z.read(fn))
            root = self.ET.fromstring(z.read("simulink/systems/system_root.xml"))
        gains = {}
        for b in root.findall(".//Block"):
            if b.attrib.get("BlockType") == "Gain":
                gval = [p.text for p in b.findall("P") if p.attrib.get("Name") == "Gain"][0]
                gains[b.attrib["Name"]] = gval
        for nm in ("Gain", "Gain2", "Gain6"):
            self.assertEqual(gains[nm], "22")
        for nm in ("Gain4", "Gain5", "Gain8"):
            self.assertEqual(gains[nm], "1.8")
        for nm in ("Gain1", "Gain3", "Gain7"):
            self.assertEqual(gains[nm], "0.28")

    def test_cero_toolboxes_pagos_ni_rotx_en_matlab(self):
        for p in self.mat_dir.glob("*.m"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for forbidden in ("dlmread", "rotx(", "readfis", "evalfis"):
                self.assertNotIn(forbidden, txt, f"{p.name} usa función restringida {forbidden}")

    def test_pesos_dbp_exportados_coinciden_con_npz(self):
        ss = np.load(ROOT / "results" / "softsensor_dbp.npz")
        v_csv = np.loadtxt(self.dm_dir / "softsensor_dbp_v.csv", delimiter=",")
        w_csv = np.loadtxt(self.dm_dir / "softsensor_dbp_w.csv", delimiter=",").reshape(-1, 1)
        c_csv = np.loadtxt(self.dm_dir / "softsensor_dbp_c.csv", delimiter=",")
        a_csv = np.loadtxt(self.dm_dir / "softsensor_dbp_a.csv", delimiter=",")
        self.assertTrue(np.allclose(ss["v"], v_csv, atol=1e-6))
        self.assertTrue(np.allclose(ss["w"], w_csv, atol=1e-6))
        self.assertTrue(np.allclose(ss["c"], c_csv, atol=1e-6))
        self.assertTrue(np.allclose(ss["a"], a_csv, atol=1e-6))

    def test_envolvente_fuzzy_mamdani_certificada_por_lyapunov_hasta_150g(self):
        rows = lyapunov_certification(ArmParams(), Kp=22.0, Ki=2.4, Kv=0.28)
        for r in rows:
            self.assertTrue(r["cumple_Kp_gt_Kg"])
            self.assertTrue(r["cumple_Kv_sin_fricción"])

    def test_supervisor_difuso_facial_mejora_far_y_bloquea_muestra_14(self):
        from PIL import Image
        from red_neuronal_caras import _generate_200_ood_descriptors

        def trap(x, a, b, c, d):
            if x <= a or x >= d: return 0.0
            if b <= x <= c: return 1.0
            return (x - a)/(b - a) if x < b else (d - x)/(d - c)

        u_grid = np.linspace(0.0, 1.0, 201)
        mf_o = [
            np.array([trap(u, -0.1, 0.0, 0.20, 0.42) for u in u_grid]),
            np.array([trap(u, 0.40, 0.58, 0.68, 0.82) for u in u_grid]),
            np.array([trap(u, 0.72, 0.86, 1.00, 1.10) for u in u_grid]),
        ]
        reg = [[1, 1, 1], [1, 2, 3], [1, 3, 3]]

        def sup(c1, dp):
            mc = [trap(c1, -0.1, 0.0, 0.46, 0.62), trap(c1, 0.54, 0.64, 0.72, 0.82), trap(c1, 0.74, 0.84, 1.00, 1.10)]
            md = [trap(dp, -0.1, 0.0, 0.26, 0.42), trap(dp, 0.34, 0.46, 0.56, 0.68), trap(dp, 0.58, 0.72, 1.00, 1.10)]
            agg = np.zeros_like(u_grid)
            for ic in range(3):
                for id_ in range(3):
                    w_r = min(mc[ic], md[id_])
                    if w_r > 0:
                        agg = np.maximum(agg, np.minimum(w_r, mf_o[reg[ic][id_] - 1]))
            uc = float(np.sum(u_grid * agg) / max(np.sum(agg), 1e-12))
            return uc, uc >= 0.55

        mod = np.load(ROOT / "results" / "modelo_facial_unificado.npz", allow_pickle=True)
        Z_val = np.loadtxt(self.dm_dir / "Z_val_pca24.csv", delimiter=",")
        Y_val = np.loadtxt(self.dm_dir / "Y_val_orig.csv", delimiter=",")

        def probs(Z):
            Xb = np.hstack([Z, np.ones((len(Z), 1))])
            n = 2.0 / (1.0 + np.exp(-np.clip(Xb @ mod["v"], -30, 30))) - 1.0
            out = n @ mod["w"]
            z = 4.5 * (out - np.max(out, axis=1, keepdims=True))
            e = np.exp(np.clip(z, -30, 30))
            return e / np.sum(e, axis=1, keepdims=True)

        Pv = probs(Z_val)
        aut_ok, aut_tot = 0, 0
        for i in range(len(Pv)):
            ps = np.sort(Pv[i])[::-1]
            _, aut = sup(ps[0], ps[0] - ps[1])
            if i == 13:  # muestra #14 (único error de Val-15)
                self.assertFalse(aut, "Muestra ambigua #14 debe ser bloqueada por el supervisor difuso")
            if aut:
                aut_tot += 1
                aut_ok += int(np.argmax(Pv[i]) == np.argmax(Y_val[i]))
        self.assertEqual(aut_tot, 10)
        self.assertEqual(aut_ok, 10)

        # Verificar mejora de FAR en los 200 patrones OOD oficiales
        ds = np.load(ROOT / "data" / "dataset_caras_50.npz", allow_pickle=True)
        pil_all = [Image.open(ROOT / "data" / "imagenes_seleccionadas" / str(rel)).convert("RGB") for rel in ds["files"]]
        X_ood = _generate_200_ood_descriptors(pil_all, seed=777)
        Z_ood = ((X_ood - mod["pca_mean"]) @ mod["pca_components"]) / mod["pca_scale"]
        P_ood = probs(Z_ood)
        ps_ood = np.sort(P_ood, axis=1)[:, ::-1]
        far_hard = 100.0 * float(np.mean(ps_ood[:, 0] >= 0.60))
        far_fuz = 100.0 * float(np.mean([sup(ps_ood[i, 0], ps_ood[i, 0] - ps_ood[i, 1])[1] for i in range(len(ps_ood))]))
        self.assertLess(far_fuz, far_hard)
        self.assertLessEqual(far_fuz, 6.5)

    def test_fuzzy_pid_mamdani_supera_pid_lyapunov_en_150g_con_cero_saturacion(self):
        from dinamica_3gdl import fast_rk4_substeps

        def trap(x, a, b, c, d):
            if x <= a or x >= d: return 0.0
            if b <= x <= c: return 1.0
            return (x - a)/(b - a) if x < b else (d - x)/(d - c)

        sg = np.linspace(0.0, 1.0, 101)
        mfs = [
            np.array([trap(s, -0.1, 0.0, 0.10, 0.45) for s in sg]),
            np.array([trap(s, 0.25, 0.50, 0.50, 0.75) for s in sg]),
            np.array([trap(s, 0.55, 0.90, 1.00, 1.10) for s in sg]),
        ]
        rkp = [[1, 1, 2], [2, 2, 3], [3, 3, 3]]
        rki = [[3, 2, 1], [3, 2, 1], [2, 1, 1]]
        rkv = [[1, 2, 3], [1, 2, 3], [2, 2, 3]]

        def gains(ea, eda, j):
            en, dn = min(1.0, ea / 0.15), min(1.0, eda / 1.00)
            me = [trap(en, -0.1, 0.0, 0.10, 0.45), trap(en, 0.20, 0.50, 0.50, 0.80), trap(en, 0.55, 0.85, 1.00, 1.10)]
            md = [trap(dn, -0.1, 0.0, 0.10, 0.45), trap(dn, 0.20, 0.50, 0.50, 0.80), trap(dn, 0.55, 0.85, 1.00, 1.10)]
            akp = np.zeros_like(sg); aki = np.zeros_like(sg); akv = np.zeros_like(sg)
            for ie in range(3):
                for id_ in range(3):
                    wr = min(me[ie], md[id_])
                    if wr > 0:
                        akp = np.maximum(akp, np.minimum(wr, mfs[rkp[ie][id_] - 1]))
                        aki = np.maximum(aki, np.minimum(wr, mfs[rki[ie][id_] - 1]))
                        akv = np.maximum(akv, np.minimum(wr, mfs[rkv[ie][id_] - 1]))
            skp = float(np.sum(sg * akp) / max(np.sum(akp), 1e-12))
            ski = float(np.sum(sg * aki) / max(np.sum(aki), 1e-12))
            skv = float(np.sum(sg * akv) / max(np.sum(akv), 1e-12))
            if j < 2:
                return 22.0 + 12.0 * skp, 1.80 + 0.60 * ski, 0.28 + 0.04 * skv
            return 22.0 + 6.0 * skp, 1.80 + 0.60 * ski, 0.28

        p_nom = ArmParams()
        p_150 = p_nom.with_uncertainty(payload=0.150)
        traj = make_pick_place_trajectory(p_nom, TEAM_STATIONS["Amit"], duration=1.60)
        dt = 0.005; N = int(round(1.95 / dt))
        q = Q_HOME.copy(); dq = np.zeros(3); ei = np.zeros(3)
        sat = 0
        for k in range(N + 1):
            t = k * dt
            qd, dqd, _ = traj(t)
            e, ed = qd - q, dqd - dq
            ei = np.clip(ei + (np.tanh(4.0 * e) / 4.0) * dt, -0.45, 0.45)
            kp = np.zeros(3); ki = np.zeros(3); kv = np.zeros(3)
            for j in range(3):
                kp[j], ki[j], kv[j] = gains(abs(e[j]), abs(ed[j]), j)
            u = kp * e + ki * ei + kv * ed + gravity_vector(p_nom, q)
            if np.any(np.abs(u) > p_150.tau_max):
                sat += 1
            tau = np.clip(u, -p_150.tau_max, p_150.tau_max)
            if k < N:
                q, dq = fast_rk4_substeps(p_150, q, dq, tau, t, dt, n_sub=5)
        err_mm = float(np.linalg.norm(fk(p_150, traj(1.95)[0]) - fk(p_150, q)) * 1000.0)
        self.assertEqual(sat, 0)
        self.assertLess(err_mm, 3.10)

    def test_softsensor_dbp_en_vivo_con_unit_delay_supera_diferenciador(self):
        from dinamica_3gdl import fast_rk4_substeps

        p_nom = ArmParams()
        p_150 = p_nom.with_uncertainty(payload=0.150)
        v_dbp = np.loadtxt(self.dm_dir / "softsensor_dbp_v.csv", delimiter=",")
        w_dbp = np.loadtxt(self.dm_dir / "softsensor_dbp_w.csv", delimiter=",").reshape(-1, 1)
        c_dbp = np.loadtxt(self.dm_dir / "softsensor_dbp_c.csv", delimiter=",")
        a_dbp = np.loadtxt(self.dm_dir / "softsensor_dbp_a.csv", delimiter=",")
        kq, kdq, kt, kv = np.loadtxt(self.dm_dir / "softsensor_dbp_scales.csv", delimiter=",")
        nv = np.loadtxt(self.dm_dir / "encoder_noise_ax12a.csv", delimiter=",")

        traj = make_pick_place_trajectory(p_nom, TEAM_STATIONS["Amit"], duration=1.60)
        q = Q_HOME.copy(); dq = np.zeros(3); ei = np.zeros(3)
        x_rec = 0.0; q2_prev = float(Q_HOME[1]); tau2_prev = float(gravity_vector(p_150, Q_HOME)[1])
        reals, hats, diffs = [], [], []
        dt = 0.005; N = int(round(1.95 / dt))
        for k in range(N + 1):
            t = k * dt
            qd, dqd, _ = traj(t)
            e, ed = qd - q, dqd - dq
            ei = np.clip(ei + (np.tanh(4.0 * e) / 4.0) * dt, -0.35, 0.35)
            tau = np.clip(22.0 * e + 1.8 * ei + 0.28 * ed + gravity_vector(p_nom, q), -p_150.tau_max, p_150.tau_max)
            if k % 2 == 0:
                q2m = float(q[1] + nv[min(len(nv) - 1, int(round(t / 0.01)))])
                dqi = q2m - q2_prev
                inp = np.array([x_rec, dqi / kdq, q2_prev / kq, tau2_prev / kt, 1.0])
                n = 2.0 / (1.0 + np.exp(np.clip(-(v_dbp.T @ inp - c_dbp) / np.maximum(a_dbp, 0.25), -20.0, 20.0))) - 1.0
                out = float((w_dbp.T @ n)[0])
                reals.append(float(dq[1])); hats.append(out * kv); diffs.append(dqi / 0.01)
                x_rec = float(np.clip(out, -2.5, 2.5)); q2_prev = q2m; tau2_prev = float(tau[1])
            if k < N:
                q, dq = fast_rk4_substeps(p_150, q, dq, tau, t, dt, n_sub=5)
        er_dbp = 100.0 * float(np.linalg.norm(np.asarray(hats) - np.asarray(reals)) / np.linalg.norm(reals))
        er_dif = 100.0 * float(np.linalg.norm(np.asarray(diffs) - np.asarray(reals)) / np.linalg.norm(reals))
        self.assertLess(er_dbp, er_dif - 3.5)
        self.assertLess(er_dbp, 9.5)
        self.assertLess(abs(hats[0]), 0.05)

    def test_bloqueo_seguro_mantiene_q_home_sin_desplazamiento(self):
        from dinamica_3gdl import fast_rk4_substeps
        p_nom = ArmParams()
        p_150 = p_nom.with_uncertainty(payload=0.150)
        q = Q_HOME.copy(); dq = np.zeros(3); ei = np.zeros(3)
        dt = 0.005
        for k in range(390):
            e, ed = Q_HOME - q, -dq
            ei = np.clip(ei + (np.tanh(4.0 * e) / 4.0) * dt, -0.45, 0.45)
            tau = np.clip(22.0 * e + 2.4 * ei + 0.28 * ed + gravity_vector(p_nom, q), -p_150.tau_max, p_150.tau_max)
            q, dq = fast_rk4_substeps(p_150, q, dq, tau, k * dt, dt, n_sub=5)
        desp_mm = float(np.linalg.norm(fk(p_150, q) - fk(p_150, Q_HOME)) * 1000.0)
        self.assertLess(desp_mm, 5.0)

    def test_cero_palabras_meta_en_scripts_matlab_nuevos(self):
        nuevos = [
            "Modelo_Dinamico_Simbolico_DH_Lyapunov.m", "Construir_Simulink_3GDL_Integrado.m",
            "Ejecutar_Demo_Simulink_Integrado.m", "sim_cargar_config_3gdl.m",
            "f_reconocer_rostro_mlp.m", "f_fuzzy_supervisor_facial.m",
            "f_fuzzy_pid_mamdani_ganancias.m", "f_trayectoria_3gdl.m",
            "f_control_3gdl_simulink.m", "f_planta_3gdl_simulink.m",
            "f_error_cartesiano_dh.m", "f_ruido_encoder_dbp.m", "f_softsensor_dbp_paso.m",
        ]
        for fn in nuevos:
            txt = (self.mat_dir / fn).read_text(encoding="utf-8").lower()
            for w in ("adversarial", "auditor", "superior"):
                self.assertNotIn(w, txt, f"{fn} contiene término interno '{w}'")

    def test_slx_integrado_homogeneidad_tasas_todos_los_mux(self):
        with self.zipfile.ZipFile(self.slx_int, "r") as z:
            root = self.ET.fromstring(z.read("simulink/systems/system_root.xml"))
            bd = z.read("simulink/blockdiagram.xml").decode("utf-8")
        self.assertIn("addpath(p_m)", bd)
        blocks = root.findall("Block")
        binfo = {}
        for b in blocks:
            sid = int(b.attrib["SID"])
            btype = b.attrib["BlockType"]
            pc = b.find("PortCounts")
            nin = int(pc.attrib.get("in", "0")) if pc is not None else 0
            nout = int(pc.attrib.get("out", "0")) if pc is not None else 0
            params = {p.attrib["Name"]: (p.text or "") for p in b.findall("P")}
            binfo[sid] = (b.attrib["Name"], btype, nin, nout, params)
            if btype == "ToWorkspace":
                self.assertEqual(params.get("MaxDataPoints"), "inf", f"{b.attrib['Name']} sin MaxDataPoints=inf")
        in_src = {}
        for ln in root.findall("Line"):
            src = [p.text for p in ln.findall("P") if p.attrib.get("Name") == "Src"][0]
            s_id = int(src.split("#")[0])
            dsts = [p.text for p in ln.findall("P") if p.attrib.get("Name") == "Dst"]
            for br in ln.findall("Branch"):
                dsts.extend([p.text for p in br.findall("P") if p.attrib.get("Name") == "Dst"])
            for dst in dsts:
                d_id, d_p = int(dst.split("#")[0]), int(dst.split(":")[1])
                in_src[(d_id, d_p)] = s_id
        out_rate = {}
        for sid, (nm, btype, nin, nout, params) in binfo.items():
            if btype in ("Clock", "Integrator"):
                out_rate[sid] = "0"
            elif btype == "Constant":
                out_rate[sid] = "inf"
            elif btype == "RateTransition":
                out_rate[sid] = params["OutPortSampleTime"]
            elif btype in ("ZeroOrderHold", "UnitDelay", "MATLABFcn") and params.get("SampleTime", "-1") != "-1":
                out_rate[sid] = params["SampleTime"]
        for _ in range(15):
            for sid, (nm, btype, nin, nout, params) in binfo.items():
                if sid in out_rate or nout == 0:
                    continue
                if all(in_src[(sid, p)] in out_rate for p in range(1, nin + 1)):
                    sr = {out_rate[in_src[(sid, p)]] for p in range(1, nin + 1)}
                    if len(sr) == 1:
                        out_rate[sid] = next(iter(sr))
        mux_cnt = 0
        for sid, (nm, btype, nin, nout, params) in binfo.items():
            if btype == "Mux":
                mux_cnt += 1
                rates = [out_rate.get(in_src[(sid, p)], "?") for p in range(1, nin + 1)]
                self.assertEqual(len(set(rates)), 1, f"Mux {nm} tasas mixtas: {rates}")
                self.assertNotIn("?", rates)
        self.assertEqual(mux_cnt, 7)

    def test_construir_simulink_sincronizado_con_slx(self):
        import re
        with self.zipfile.ZipFile(self.slx_int, "r") as z:
            root = self.ET.fromstring(z.read("simulink/systems/system_root.xml"))
        slx_names = {b.attrib["Name"] for b in root.findall("Block")}
        m_txt = (self.mat_dir / "Construir_Simulink_3GDL_Integrado.m").read_text(encoding="utf-8")
        m_names = set(re.findall(r"\[mdl\s*'/([^']+)'\]", m_txt))
        self.assertEqual(slx_names, m_names)

    def test_fuzzy_pid_mamdani_aprueba_8_de_8_y_12_de_12_con_cero_sat_en_7_de_8(self):
        from controladores_10 import BaseController

        def trap(x, a, b, c, d):
            if x <= a or x >= d: return 0.0
            if b <= x <= c: return 1.0
            return (x - a)/(b - a) if x < b else (d - x)/(d - c)

        sg = np.linspace(0.0, 1.0, 101)
        mfs = [
            np.array([trap(s, -0.1, 0.0, 0.10, 0.45) for s in sg]),
            np.array([trap(s, 0.25, 0.50, 0.50, 0.75) for s in sg]),
            np.array([trap(s, 0.55, 0.90, 1.00, 1.10) for s in sg]),
        ]
        rkp = [[1, 1, 2], [2, 2, 3], [3, 3, 3]]
        rki = [[3, 2, 1], [3, 2, 1], [2, 1, 1]]
        rkv = [[1, 2, 3], [1, 2, 3], [2, 2, 3]]

        class FuzzyLyapCtrl(BaseController):
            def __init__(self, p): super().__init__(p); self.ei = np.zeros(3)
            def reset(self): self.ei = np.zeros(3)
            def step(self, t, dt, q, dq, qd, dqd, ddqd):
                e, ed = qd - q, dqd - dq
                self.ei = np.clip(self.ei + (np.tanh(4.0 * e) / 4.0) * dt, -0.45, 0.45)
                kp = np.zeros(3); ki = np.zeros(3); kv = np.zeros(3)
                for j in range(3):
                    en, dn = min(1.0, abs(e[j]) / 0.15), min(1.0, abs(ed[j]) / 1.00)
                    me = [trap(en, -0.1, 0.0, 0.10, 0.45), trap(en, 0.20, 0.50, 0.50, 0.80), trap(en, 0.55, 0.85, 1.00, 1.10)]
                    md = [trap(dn, -0.1, 0.0, 0.10, 0.45), trap(dn, 0.20, 0.50, 0.50, 0.80), trap(dn, 0.55, 0.85, 1.00, 1.10)]
                    akp = np.zeros_like(sg); aki = np.zeros_like(sg); akv = np.zeros_like(sg)
                    for ie in range(3):
                        for id_ in range(3):
                            wr = min(me[ie], md[id_])
                            if wr > 0:
                                akp = np.maximum(akp, np.minimum(wr, mfs[rkp[ie][id_] - 1]))
                                aki = np.maximum(aki, np.minimum(wr, mfs[rki[ie][id_] - 1]))
                                akv = np.maximum(akv, np.minimum(wr, mfs[rkv[ie][id_] - 1]))
                    skp = float(np.sum(sg * akp) / max(np.sum(akp), 1e-12))
                    ski = float(np.sum(sg * aki) / max(np.sum(aki), 1e-12))
                    skv = float(np.sum(sg * akv) / max(np.sum(akv), 1e-12))
                    kp[j] = 22.0 + (12.0 if j < 2 else 6.0) * skp
                    ki[j] = 1.80 + 0.60 * ski
                    kv[j] = 0.28 + (0.04 if j < 2 else 0.0) * skv
                return kp * e + ki * self.ei + kv * ed + gravity_vector(self.p, q)

        p_nom = ArmParams()
        traj = make_pick_place_trajectory(p_nom)
        ctrl = FuzzyLyapCtrl(p_nom)
        zero_sat = 0
        for sc in get_8_scenarios(p_nom):
            s = simulate_closed_loop(sc["plant"], ctrl, traj, T_total=1.95, dt=0.005, noise_q=sc["noise_q"], noise_dq=sc["noise_dq"], dist_fn=sc["dist"])
            self.assertTrue(s["cumple"], f"Modo 2 falló escenario {sc['id']}")
            if s["pct_sat"] == 0.0:
                zero_sat += 1
        self.assertGreaterEqual(zero_sat, 7)
        for mf in (0.80, 1.00, 1.25):
            for pay in (0.0, 0.150):
                for vf in (0.40, 1.40):
                    s = simulate_closed_loop(p_nom.with_uncertainty(m2_factor=mf, m3_factor=mf, payload=pay, viscous_factor=vf), ctrl, traj, T_total=1.95, dt=0.005)
                    self.assertTrue(s["cumple"], f"Modo 2 falló barrido mf={mf}, pay={pay}, vf={vf}")

    def test_fig11_y_verificacion_complementaria_existen(self):
        fig11 = ROOT / "results" / "figuras" / "fig11_simulink_integrado.png"
        self.assertTrue(fig11.is_file())
        self.assertGreater(fig11.stat().st_size, 50000)
        vc = json.loads((ROOT / "results" / "verificacion_complementaria.json").read_text(encoding="utf-8"))
        self.assertLess(vc["b1_rbf_emod"]["long_150g_15s"]["W_norm_max"], vc["b1_rbf_emod"]["W_bound_fro"])
        self.assertEqual(vc["c1_mcnemar_cv50"]["mlp_vs_lda"]["p"], 1.0)
        self.assertLess(vc["c1_mcnemar_cv50"]["mlp_vs_1nn"]["p"], 0.01)

    def test_zoh_nsga2_estable_bajo_incertidumbre_inercia_mas_menos_40pct(self):
        from scipy.linalg import expm
        g = np.loadtxt(self.dm_dir / "ganancias_nsga2.csv", delimiter=",")
        T = 0.005
        for alpha in (0.60, 0.80, 1.00, 1.20, 1.40, 2.50):
            for ax in range(3):
                Ac = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
                Bc = np.array([[0.0], [0.0], [1.0 / alpha]])
                M_aug = np.zeros((4, 4)); M_aug[:3, :3] = Ac * T; M_aug[:3, 3:4] = Bc * T
                E = expm(M_aug); Ad, Bd = E[:3, :3], E[:3, 3:4]
                K = np.array([[g[ax + 3], g[ax], g[ax + 6]]])
                rho = float(np.max(np.abs(np.linalg.eigvals(Ad - Bd @ K))))
                self.assertLess(rho, 1.0, f"ZOH inestable en alpha={alpha}, eje={ax+1}: rho={rho}")

    def test_rbf_horizonte_largo_15s_acotado_sin_deriva(self):
        import math
        from dinamica_3gdl import fast_rk4_substeps
        p_nom = ArmParams(); p_150 = p_nom.with_uncertainty(payload=0.150)
        ctrl8 = build_all_10_controllers(p_nom)[7]; ctrl8.reset()
        q_amit = ik(p_nom, TEAM_STATIONS["Amit"], -1)
        q = Q_HOME.copy(); dq = np.zeros(3); dt = 0.005
        w_max = 0.0
        for k in range(3000):  # 15.0 s
            t = k * dt; w = 2.0 * math.pi / 3.0
            s = 0.5 * (1.0 - math.cos(w * t)); sd = 0.5 * w * math.sin(w * t); sdd = 0.5 * (w**2) * math.cos(w * t)
            span = q_amit - Q_HOME
            tau = np.clip(ctrl8.step(t, dt, q, dq, Q_HOME + s * span, sd * span, sdd * span), -p_150.tau_max, p_150.tau_max)
            w_max = max(w_max, float(np.linalg.norm(ctrl8.W)))
            q, dq = fast_rk4_substeps(p_150, q, dq, tau, t, dt, n_sub=5)
        self.assertLess(w_max, 1.0)
        self.assertTrue(np.all(np.isfinite(q)))

    def test_dbp_supera_diferenciador_en_ruido_ax12a_y_trayectoria_senoidal(self):
        vc = json.loads((ROOT / "results" / "verificacion_complementaria.json").read_text(encoding="utf-8"))
        for row in vc["d4_dbp_ruido_ax12a"]:
            self.assertLess(row["dbp_pct"], row["diff_pct"])
            self.assertLess(row["dbp_pct"], row["mlp_pct"])
        self.assertLess(vc["d5_dbp_ood_multisenoidal_100g"]["dbp_pct"], vc["d5_dbp_ood_multisenoidal_100g"]["diff_pct"])

    def test_slx_tiene_bloque_cinematica_directa_dh_xyz(self):
        with self.zipfile.ZipFile(self.slx_int, "r") as z:
            root = self.ET.fromstring(z.read("simulink/systems/system_root.xml"))
        bnames = {b.attrib["Name"]: b for b in root.findall("Block")}
        for nm in ("Cinematica_Directa_DH_XYZ", "Scope_Cartesiano_XYZ_mm", "Display_XYZ_Final_mm", "ToWS_xyz"):
            self.assertIn(nm, bnames, f"Falta bloque {nm} en .slx")
        fcn_p = [p.text for p in bnames["Cinematica_Directa_DH_XYZ"].findall("P") if p.attrib.get("Name") == "MATLABFcn"]
        self.assertEqual(fcn_p, ["f_cinematica_directa_dh(u)"])

    def test_basereg_7x7_movil_antisimetrica_y_monotona(self):
        from estacionamiento_movil_difuso import BASE_REG_CORREGIDA
        B = BASE_REG_CORREGIDA
        self.assertEqual(B.shape, (7, 7))
        self.assertEqual(int(B[3, 3]), 4)
        for r in range(7):
            for c in range(7):
                self.assertEqual(int(B[6 - r, 6 - c]), 8 - int(B[r, c]))
            for c in range(6):
                self.assertGreaterEqual(int(B[r, c]), int(B[r, c + 1]))
        for r in range(6):
            for c in range(7):
                self.assertLessEqual(int(B[r, c]), int(B[r + 1, c]))

    def test_movil_difuso_aprueba_8_peores_casos_y_63_malla(self):
        from estacionamiento_movil_difuso import (
            BASE_REG_CORREGIDA, BASE_REG_ORIGINAL, WORST_CASES_8,
            simular_estacionamiento, evaluar_malla_exhaustiva
        )
        for c in WORST_CASES_8:
            r = simular_estacionamiento(BASE_REG_CORREGIDA, c["xini"], c["yini"], c["Pini"], c["xdes"])
            self.assertTrue(r["estacionado"], f"Falla peor caso {c['id']}: {r}")
        m_orig = evaluar_malla_exhaustiva(BASE_REG_ORIGINAL)
        m_corr = evaluar_malla_exhaustiva(BASE_REG_CORREGIDA)
        self.assertEqual(m_corr["aprobados"], 63)
        self.assertGreater(m_corr["aprobados"], m_orig["aprobados"])
        self.assertLess(m_corr["max_err_x"], 1.5)
        self.assertLess(m_corr["max_err_phi"], 3.5)

    def test_fig12_y_json_movil_difuso_existen(self):
        fig12 = ROOT / "results" / "figuras" / "fig12_estacionamiento_movil_difuso.png"
        j12 = ROOT / "results" / "estacionamiento_movil_difuso.json"
        self.assertTrue(fig12.is_file() and fig12.stat().st_size > 50000)
        data = json.loads(j12.read_text(encoding="utf-8"))
        self.assertEqual(data["peores_8_corregida_ok"], 8)
        self.assertEqual(data["malla_63_corregida"]["aprobados"], 63)

    def test_matlab_movil_difuso_coincide_con_basereg_corregida(self):
        txt = (self.mat_dir / "Estacionamiento_Robot_Movil_Difuso.m").read_text(encoding="utf-8")
        for row_str in ("3  2  1  1  1  1  1", "7  7  7  4  1  1  1", "7  7  7  7  7  6  5"):
            self.assertIn(row_str, txt)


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
