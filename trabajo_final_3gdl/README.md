# Trabajo Final — Robótica y Sistemas Autónomos (Brazo 3 GDL + IA)

**Universidad Nacional de Ingeniería (UNI)** · Maestría en Inteligencia Artificial  
**Grupo 2:** Amit Roy Flores Rivera, Franklin Enrique Alegría Barboza, José Luis Espinoza Chamaya, Raquel Medianero Huari y Yasmín Mariela Urrego Montoya.

![Gemelo Digital 3D MuJoCo del Brazo 3 GDL](results/figuras/fig8_gemelo_mujoco_3d.png)

---

## Entregable Principal (Informe Técnico PDF)
- **Informe Técnico Final Integral (28 págs., carátula UNI, 10 figuras 300 DPI, 19 tablas, Anexos con código MATLAB):**  
  [`Informe_Final_Robotica_3GDL_Grupo2_UNI.pdf`](Informe_Final_Robotica_3GDL_Grupo2_UNI.pdf)  
- **Fuente LaTeX:** [`Informe_Final_Robotica_3GDL_Grupo2_UNI.tex`](Informe_Final_Robotica_3GDL_Grupo2_UNI.tex)

---

## Resultados Verificados (90/90 Pruebas Automáticas Aprobadas)

| Módulo | Resultado Verificado |
|---|---|
| **Cinemática DH + Euler-Lagrange vs. MuJoCo** | Masas exactas Conejo Benítez (2021, Tabla 3.7): $m_1=0.147$, $m_2=0.116$, $m_3=0.080\text{ kg}$ ($I_1=2.0\times 10^{-4}\text{ kg}\cdot\text{m}^2$); consistencia entre solucionadores: `9.02e-17 m` (FK), `2.07e-9 kg·m²` ($M$), `2.45e-9 N·m` ($g, C$). |
| **Lyapunov PID No Lineal (Sesión 10)** | $K_p=22.0, K_i=1.8, K_v=0.28$: cumple $K_p > K_g$ y $K_v > K_{v,\min}$ **sin depender de $F_v$** en dominio no saturado hasta `150 g` (`1.49×`–`10.54×`); aprueba `8/8` escenarios y `12/12` barridos (`0.0%` sat.). |
| **10 Controladores + NSGA-II Multi-Semilla** | 3 leyes logran **`8/8`** (`3/3` diseño + `5/5` OOS), **`12/12`** barridos y **`0.0%` sat.** a `150 g`: **`8. CTC+Neuro-RBF`** lidera precisión (`0.02 mm`, `0.412°`), **`10. CTC-PID NSGA-II`** lidera ganancias fijas offline + polos ZOH $\rho \le 0.9936 < 1$ + ciclo térmico $D_{\max}=28.0\%$ (`0.62 mm`), y **`2. PID-Lyapunov`** lidera sin modelo dinámico (`3.36 mm`). |
| **Reconocimiento Facial (10 fotos únicas/persona)** | Dataset balanceado deduplicado ($5\times 10=50$, 7 duplicados eliminados, **0 fuga `TIMEBURST`** en Raquel) + 12 fotos reales en hold-out exploratorio (`12/12`, Raquel `0/0` declarado). MLP del curso (`HOG+YCbCr → PCA-24 → MLP 25-12-5`, 7 prácticas anti-sobreajuste): **`93.33%`** Val-15 (IC95% `[70.2%, 98.8%]`), **`88.00% ± 8.37%`** CV 5-Fold (IC95% `[76.2%, 94.4%]`, iguala a LDA/Logística L2 y supera a 1-NN `58%` y 3-NN `62%`), curva FAR/FRR Out-of-Fold sobre **200 patrones OOD** (`umbral = 0.60`). |
| **Soft Sensor Recurrente DBP (Sesión 14)** | `RNN-DBP` (12 neuronas) en trayectoria no vista de `150 g` con ruido encoder ($\sigma_q=0.0005\text{ rad}$): **`10.05%`** (`6.60%` sin ruido), superando a diferenciador numérico (`12.75%`) y MLP estático (`14.58%`). |
| **MATLAB + Simulink + Verificación** | 10/10 controladores en MATLAB (`readmatrix`, sin `dlmread`), scripts neuronales y DBP, [`Control_PID_NO_LINEAL_3GDL.slx`](matlab/Control_PID_NO_LINEAL_3GDL.slx), y **90/90 pruebas aprobadas**. |

---

## Estructura del Directorio
```
trabajo_final_3gdl/
├── EJECUTAR_DEMO.bat                                   # Demo interactiva 3D MuJoCo + Reconocimiento Facial unificado
├── Informe_Final_Robotica_3GDL_Grupo2_UNI.pdf          # Informe Técnico Final Integral (28 págs. + Anexos MATLAB)
├── Informe_Final_Robotica_3GDL_Grupo2_UNI.tex          # Fuente LaTeX reproducible
├── requirements.txt                                    # Dependencias Python
├── models/brazo_3d_exacto.xml                          # Modelo MuJoCo 3D (Conejo Benítez 2021)
├── src/                                                # Cinemática, dinámica, 10 controladores, NSGA-II, MLP, DBP y Demo GUI
├── matlab/                                             # Suite MATLAB completa + Simulink (.slx)
├── data/                                               # Dataset deduplicado (5x10=50) y CSVs para MATLAB
├── results/                                            # Pesos unificados, métricas JSON y 10 figuras a 300 DPI
└── tests/test_suite_completa.py                        # 90 pruebas automáticas (100% PASS)
```

## Ejecución Rápida
```powershell
pip install -r requirements.txt
python tests/test_suite_completa.py        # Ejecuta las 90 pruebas automáticas
python src/demo_gui.py                     # Lanza la Demo Interactiva 3D + Reconocimiento Facial
```

## Alcance de Seguridad y Ética
- **Seguridad (ISO 10218 / ISO/TS 15066):** El módulo facial 2D se usa únicamente como disparador académico de selección de estación en simulación; carece de detección de vida (*anti-spoofing*) y no sustituye enclavamientos físicos certificados.
- **Ética y privacidad:** Las fotografías pertenecen exclusivamente a los cinco coautores del Grupo 2, con consentimiento informado voluntario para uso estrictamente académico en la UNI.
