# Trabajo Final — Robótica y Sistemas Autónomos (Brazo 3 GDL + IA)

**Universidad Nacional de Ingeniería (UNI)** · Maestría en Inteligencia Artificial  
**Grupo 2:** Amit Roy Flores Rivera, Franklin Enrique Alegría Barboza, José Luis Espinoza Chamaya, Raquel Medianero Huari y Yasmín Mariela Urrego Montoya.

![Modelo Digital de Simulación 3D MuJoCo del Brazo 3 GDL](results/figuras/fig8_gemelo_mujoco_3d.png)

---

## Entregables Principales
- **Informe Técnico Final Integral (carátula UNI, 12 figuras 300 DPI, 24 tablas, Anexos Evidencia/Seudocódigo/Código MATLAB-Mamdani y log 118/118):**  
  [`Informe_Final_Robotica_3GDL_Grupo2_UNI.pdf`](Informe_Final_Robotica_3GDL_Grupo2_UNI.pdf)  
- **Fuente LaTeX:** [`Informe_Final_Robotica_3GDL_Grupo2_UNI.tex`](Informe_Final_Robotica_3GDL_Grupo2_UNI.tex)
- **Presentación Ejecutiva 16:9 (16 diapositivas + Notas del Orador) y Guion 5 Integrantes:**  
  [`Presentacion_Final_Robotica_3GDL_Grupo2_UNI.pptx`](Presentacion_Final_Robotica_3GDL_Grupo2_UNI.pptx) · [`Presentacion_Final_Robotica_3GDL_Grupo2_UNI.pdf`](Presentacion_Final_Robotica_3GDL_Grupo2_UNI.pdf) · [`Guion_Exposicion_5_Integrantes.pdf`](Guion_Exposicion_5_Integrantes.pdf)
- **Demostración Integrada MATLAB Online / Simulink (59 bloques, 0 toolboxes pagos) + Robot Móvil Difuso 7×7:**  
  [`matlab/Sistema_Integrado_3GDL_Simulink.slx`](matlab/Sistema_Integrado_3GDL_Simulink.slx) · [`matlab/Demo_Animacion_5_Rostros_Simulink.m`](matlab/Demo_Animacion_5_Rostros_Simulink.m) · [`matlab/Estacionamiento_Robot_Movil_Difuso.m`](matlab/Estacionamiento_Robot_Movil_Difuso.m) · [`matlab/Ejecutar_Demo_Simulink_Integrado.m`](matlab/Ejecutar_Demo_Simulink_Integrado.m)

---

## Resultados Verificados (118/118 Pruebas Automáticas Aprobadas)

| Módulo | Resultado Verificado |
|---|---|
| **Cinemática DH (`DHL`) + Euler-Lagrange vs. MuJoCo** | Masas exactas Conejo Benítez (2021, Tabla 3.7): $m_1=0.147$, $m_2=0.116$, $m_3=0.080\text{ kg}$ ($I_1=2.0\times 10^{-4}\text{ kg}\cdot\text{m}^2$); consistencia entre solucionadores de software: `9.02e-17 m` (FK), `2.07e-9 kg·m²` ($M$), `2.45e-9 N·m` ($g, C$). |
| **Lyapunov PID No Lineal (Sesión 10)** | $K_p=22.0, K_i=1.8, K_v=0.28$: cumple $K_p > K_g$ y $K_v > K_{v,\min}$ **sin depender de $F_v$** en dominio no saturado hasta `150 g` (`1.49×`–`10.54×`, $M_{\min}=I_1=2.0\times 10^{-4}$ vs. $\lambda_{\min}(M)=2.01\times 10^{-4}$); aprueba `8/8` escenarios y `12/12` barridos (`0.0%` sat. en `7/8` esc. incl. `150 g`, `13.55%` sat. transitoria en `E3`). |
| **10 Controladores + NSGA-II Multi-Semilla** | 3 leyes base logran **`8/8`** (`3/3` diseño + `5/5` OOS) y **`12/12`** barridos: **`8. CTC+Neuro-RBF`** lidera precisión (`0.02 mm`, `0.412°`, **`0.0%` sat. en 8/8 y 12/12**, pesos $W=0$ online sin fuga), **`10. CTC-PID NSGA-II`** lidera ganancias fijas offline + polos ZOH $\rho \le 0.9936 < 1$ + ciclo térmico $D_{\max}=28.0\%$ (`0.62 mm`, **`0.0%` sat. en 8/8 y 12/12**), y **`2. PID-Lyapunov`** lidera sin modelo dinámico $M(q)$ (`3.36 mm`). |
| **Reconocimiento Facial (10 fotos únicas/persona)** | Dataset balanceado deduplicado ($5\times 10=50$, 7 duplicados eliminados, **0 fuga `TIMEBURST`**) + 12 fotos reales en hold-out exploratorio (`12/12` sobre 4/5 integrantes; `Raquel: 0/0` declarado). MLP del curso (`HOG+YCbCr → PCA-24 → MLP 25-12-5`, 7 prácticas anti-sobreajuste): **`93.33%`** Val-15 (IC95% `[70.2%, 98.8%]`), **`88.00% ± 8.37%`** CV 5-Fold (IC95% `[76.2%, 94.4%]`, **paridad estadística** con LDA `88.0%` y Logística L2 `88.0%`; supera a 1-NN `58.0%` y 3-NN `62.0%`), curva FAR/FRR OOF sobre **200 patrones OOD sintéticos no-rostro** (`umbral = 0.60`, FAR `8.5%`). |
| **Supervisor Difuso Mamdani + PID Difuso-Lyapunov (Sesión 14 + 10)** | Lógica Difusa Mamdani pura en MATLAB (sin Fuzzy Toolbox): sobre `(confianza c1, margen Δp)` reduce el FAR OOD de `8.50%` a **`6.00%`** (`94.0%` rechazo), logra **`10/10` (`100%`)** en autorizados bloqueando la muestra ambigua `#14` en `Q_HOME`, y modula velocidad en `CAUTELA` (`v = 75%`, `D_max = 29.6%`). El **PID Difuso Mamdani-Lyapunov** (`Kp ∈ [22, 34/28]`, `Ki ∈ [1.8, 2.4]`, `Kv ∈ [0.28, 0.32/0.28]`, certificado sin `Fv` hasta `150 g`) mejora a **`3.04 mm`** (`0.63°` RMS) en `150 g` y aprueba **`8/8`** escenarios y **`12/12`** barridos (`0.0%` sat. en `7/8` esc.). |
| **Soft Sensor Recurrente DBP (Sesión 14)** | `RNN-DBP` (12 neuronas) evaluado en **5 trayectorias no vistas (`40–150 g`)** con ruido de encoder ($\sigma_q=0.0005\text{ rad}$): **`9.02% ± 1.72%`** (peor caso `11.43%`, 3 semillas en T1: `9.74% ± 0.13%`, señal limpia `5.64% ± 1.35%`), superando a diferenciador numérico (`12.16% ± 2.40%`), MLP estático (`12.24% ± 2.75%`) y observador de Luenberger nominal (`121.97% ± 62.96%`). En vivo dentro de Simulink a `100 Hz` (`Unit Delay` recurrente): **`8.57%–8.90%`** vs. `13.17%–13.26%` del diferenciador. |
| **Estacionamiento Robot Móvil Difuso (`BaseReg` 7×7)** | Tabla de inferencia Mamdani 7×7 corregida (`Estacionamiento_Robot_Movil_Difuso.m`, antisimétrica y monótona sobre `fuzzycarz_modificado.m`): eleva éxito de `5/63 (7.9%)` original a **`63/63 (100.0%)`** y **`8/8 (100.0%)`** en peores casos invertidos (`-85°/260°`), con `máx |Δx| = 1.10 u` y `máx |Δφ| = 2.76°`. |
| **MATLAB Online + Simulink + Verificación** | [`Sistema_Integrado_3GDL_Simulink.slx`](matlab/Sistema_Integrado_3GDL_Simulink.slx) (59 bloques estándar incl. `Cinematica_Directa_DH_XYZ` → `Scope_Cartesiano_XYZ_mm` para visualizar 3 puntos `A→B→C`, `ode4` `dt=1 ms`, `7/7` Mux tasa-homogéneos, 0 lazos algebraicos), [`Control_PID_NO_LINEAL_3GDL.slx`](matlab/Control_PID_NO_LINEAL_3GDL.slx) (`Kp=22, Ki=1.8, Kv=0.28`), suite completa en `matlab/`, log [`results/test_log_completo.txt`](results/test_log_completo.txt) y **118/118 pruebas aprobadas**. |

---

## Estructura del Directorio
```
trabajo_final_3gdl/
├── EJECUTAR_DEMO.bat                                   # Demo interactiva 3D MuJoCo + Reconocimiento Facial unificado
├── Informe_Final_Robotica_3GDL_Grupo2_UNI.pdf          # Informe Técnico Final Integral (carátula UNI + Anexos MATLAB)
├── Informe_Final_Robotica_3GDL_Grupo2_UNI.tex          # Fuente LaTeX reproducible
├── requirements.txt                                    # Dependencias Python
├── models/brazo_3d_exacto.xml                          # Modelo digital de simulación 3D MuJoCo (Conejo Benítez 2021)
├── src/                                                # Cinemática, dinámica, 10 controladores, NSGA-II, MLP, DBP y Demo GUI
├── matlab/                                             # Suite MATLAB Online + Simulink integrado (Sistema_Integrado_3GDL_Simulink.slx)
├── data/                                               # Dataset deduplicado (5x10=50) y CSVs (caras, NSGA-II, pesos DBP y ruido AX-12A)
├── results/                                            # Pesos unificados, métricas JSON, log 113/113 y 11 figuras a 300 DPI
└── tests/test_suite_completa.py                        # 113 pruebas automáticas (100% PASS)
```

## Ejecución Rápida
```powershell
# Python / MuJoCo / Suite de pruebas
pip install -r requirements.txt
python tests/test_suite_completa.py        # Ejecuta las 113 pruebas automáticas y genera results/test_log_completo.txt
python src/demo_gui.py                     # Lanza la Demo Interactiva 3D + Reconocimiento Facial
```
```matlab
% MATLAB Online (ubicarse en la carpeta matlab/)
Ejecutar_Demo_Simulink_Integrado           % Corre MLP Facial + Fuzzy Mamdani + Simulink 150 g (3 modos + Cautela + Bloqueo) + 4 figuras
```

## Alcance de Seguridad y Ética
- **Seguridad (ISO 10218 / ISO/TS 15066):** El módulo facial 2D se usa únicamente como disparador académico de selección de estación en simulación; carece de detección de vida (*anti-spoofing*) y no sustituye enclavamientos físicos certificados.
- **Ética y privacidad:** Las fotografías pertenecen exclusivamente a los cinco coautores del Grupo 2, con consentimiento informado voluntario para uso estrictamente académico en la UNI.
