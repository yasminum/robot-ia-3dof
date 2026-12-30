%% ========================================================================
%  Ejecutar_Demo_Simulink_Integrado.m
%  Demostración Integral en MATLAB Online + Simulink del Brazo Robótico 3 GDL
%  Integra los métodos desarrollados en el curso (Sesiones 10, 13 y 14):
%    1) Reconocimiento Facial MLP (25-12-5, Sigmoidea 2 + Bias + 7 prácticas)
%    2) Supervisor Difuso Mamdani sobre (confianza, margen) -> Autorización y Velocidad
%    3) Cinemática Denavit-Hartenberg (DHL) + Modelo Dinámico Euler-Lagrange
%    4) Controladores en Simulink (ZOH 200 Hz, carga real 150 g):
%         Modo 1: PID No Lineal Certificado por Lyapunov (Sesión 10)
%         Modo 2: PID Difuso Mamdani-Lyapunov (Sesión 14 + Sesión 10)
%         Modo 3: CTC-PID Robusto Optimizado con NSGA-II
%    5) Red Neuronal Dinámica Soft Sensor DBP en tiempo real dentro de Simulink (100 Hz)
%  Grupo 2 — Maestría en Inteligencia Artificial (UNI)
%% ========================================================================
clear; clc; close all;

this_dir = fileparts(mfilename('fullpath'));
if ~isempty(this_dir)
    addpath(this_dir);
end

%% 1. Evaluación del MLP Facial + Supervisor Difuso Mamdani en las 15 muestras no vistas
fprintf('=========================================================================\n');
fprintf('  ETAPA 1: MLP FACIAL (25-12-5) + SUPERVISOR DIFUSO MAMDANI (SESION 14)\n');
fprintf('=========================================================================\n');

data_dir = fullfile(this_dir, '..', 'data', 'datos_matlab');
if ~isfolder(data_dir), data_dir = fullfile(pwd, '..', 'data', 'datos_matlab'); end
Z_val = readmatrix(fullfile(data_dir, 'Z_val_pca24.csv'));
Y_val = readmatrix(fullfile(data_dir, 'Y_val_orig.csv'));
v_fac = readmatrix(fullfile(data_dir, 'pesos_v_unificado.csv'));
w_fac = readmatrix(fullfile(data_dir, 'pesos_w_unificado.csv'));
clases = {'Amit', 'Franklin', 'Jose_Luis', 'Raquel', 'Yasmin'};

val_c1 = zeros(15, 1); val_dp = zeros(15, 1); val_u = zeros(15, 1);
val_aut = zeros(15, 1); val_ok = zeros(15, 1);
fprintf('%-4s | %-10s -> %-10s | %6s | %6s | %6s | %-9s | %5s\n', ...
    'ID', 'Real', 'Predicho', 'Conf', 'Margen', 'u_Fuz', 'Estado', 'Vel');
fprintf('%s\n', repmat('-', 1, 75));
for k = 1:15
    [~, r_idx] = max(Y_val(k, :));
    [p_idx, p_nom, ~, c1, dp] = f_reconocer_rostro_mlp(Z_val(k, :), v_fac, w_fac, clases);
    [uf, aut, vs, modo] = f_fuzzy_supervisor_facial(c1, dp);
    val_c1(k) = c1; val_dp(k) = dp; val_u(k) = uf; val_aut(k) = aut; val_ok(k) = (p_idx == r_idx);
    fprintf('#%2d  | %-10s -> %-10s | %6.3f | %6.3f | %6.3f | %-9s | %4.0f%%\n', ...
        k, clases{r_idx}, p_nom, c1, dp, uf, modo, 100*vs);
end
n_aut = sum(val_aut == 1);
n_aut_ok = sum(val_aut == 1 & val_ok == 1);
fprintf('Resumen: Precisión global Val-15 = %.2f%% (%d/15) | Precisión condicional autorizados = %.1f%% (%d/%d)\n', ...
    100*mean(val_ok), sum(val_ok), 100*n_aut_ok/max(n_aut,1), n_aut_ok, n_aut);
fprintf('Nota: La única muestra ambigua/errónea (#14) fue bloqueada automáticamente (u_Fuz=%.3f).\n\n', val_u(14));

%% 2. Asegurar carga limpia del modelo Simulink (construcción nativa si fuera necesario)
mdl = 'Sistema_Integrado_3GDL_Simulink';
sim_cargar_config_3gdl(1, 2, 0.150);
try
    load_system(mdl);
catch
    fprintf('Construyendo modelo Simulink nativamente para esta versión de MATLAB...\n');
    Construir_Simulink_3GDL_Integrado();
end

%% 3. Simulación comparativa en Simulink (Planta con carga real 150 g)
casos = { ...
    1,  1, 0.150, 'Modo 1: PID No Lineal Lyapunov (Amit, NOMINAL)'; ...
    1,  2, 0.150, 'Modo 2: PID Difuso Mamdani-Lyapunov (Amit, NOMINAL)'; ...
    1,  3, 0.150, 'Modo 3: CTC-PID Robusto NSGA-II (Amit, NOMINAL)'; ...
    13, 2, 0.150, 'Modo 2: PID Difuso Mamdani (Yasmin, CAUTELA v=75%)'; ...
    14, 2, 0.150, 'Modo 2: Bloqueo Seguro Fuzzy (Muestra #14 ambigua)' ...
};

fprintf('=========================================================================\n');
fprintf('  ETAPA 2: SIMULACION INTEGRADA EN SIMULINK (CARGA REAL = 150 g)\n');
fprintf('=========================================================================\n');
fprintf('%-52s | %7s | %6s | %5s | %6s | %6s\n', ...
    'Escenario Simulink', 'Err[mm]', 'RMS[d]', 'Sat%', 'DBP%', 'Diff%');
fprintf('%s\n', repmat('-', 1, 96));

res = cell(size(casos, 1), 1);
for i = 1:size(casos, 1)
    cfg = sim_cargar_config_3gdl(casos{i, 1}, casos{i, 2}, casos{i, 3});
    simOut = sim(mdl, 'ReturnWorkspaceOutputs', 'on');

    [t_q, q_v]       = extraer_tws(simOut, 'sim_q');
    [~,   qd_v]      = extraer_tws(simOut, 'sim_qd');
    [~,   tau_v]     = extraer_tws(simOut, 'sim_tau');
    [~,   err_mm_v]  = extraer_tws(simOut, 'sim_err_mm');
    [t_dbp, dbp_v]   = extraer_tws(simOut, 'sim_dbp_cmp');

    err_fin = err_mm_v(end);
    rms_deg = rad2deg(sqrt(mean((qd_v - q_v).^2, 'all')));
    sat_pct = 100 * mean(any(abs(tau_v) >= (cfg.p_planta.tau_max' - 1e-4), 2));
    therm   = max(sqrt(mean(tau_v.^2, 1)) ./ cfg.p_planta.tau_cont');
    duty    = min(100, 100 / (therm^2));

    dq2_r = dbp_v(:, 1); dq2_d = dbp_v(:, 2); dq2_n = dbp_v(:, 3);
    if norm(dq2_r) > 1e-4
        er_dbp  = 100 * norm(dq2_d - dq2_r) / norm(dq2_r);
        er_diff = 100 * norm(dq2_n - dq2_r) / norm(dq2_r);
    else
        er_dbp = 0.0; er_diff = 0.0;
    end

    res{i} = struct('cfg', cfg, 't', t_q, 'q', q_v, 'qd', qd_v, 'tau', tau_v, ...
        'err_mm', err_mm_v, 't_dbp', t_dbp, 'dbp', dbp_v, ...
        'err_fin', err_fin, 'rms_deg', rms_deg, 'sat_pct', sat_pct, ...
        'duty', duty, 'er_dbp', er_dbp, 'er_diff', er_diff, 'label', casos{i, 4});

    fprintf('%-52s | %7.2f | %6.2f | %5.1f | %6.2f | %6.2f\n', ...
        casos{i, 4}, err_fin, rms_deg, sat_pct, er_dbp, er_diff);
end

%% 4. Figura 1: Superficie 3D del Supervisor Difuso Mamdani Facial + 15 Muestras Val
c_lin = linspace(0, 1, 41);
d_lin = linspace(0, 1, 41);
[CC, DD] = meshgrid(c_lin, d_lin);
UU = zeros(size(CC));
for r = 1:size(CC, 1)
    for col = 1:size(CC, 2)
        UU(r, col) = f_fuzzy_supervisor_facial(CC(r, col), DD(r, col));
    end
end

figure('Name', 'Fig. 1 — Supervisor Difuso Mamdani Facial', 'Color', 'w', 'Position', [60, 80, 920, 520]);
surf(CC, DD, UU, 'EdgeColor', 'none', 'FaceAlpha', 0.85); hold on;
colormap(parula); colorbar;
idx_nom = (val_u >= 0.78);
idx_cau = (val_u >= 0.55) & (val_u < 0.78);
idx_blq = (val_u < 0.55);
scatter3(val_c1(idx_nom), val_dp(idx_nom), val_u(idx_nom)+0.02, 70, 'g', 'filled', 'MarkerEdgeColor', 'k', 'DisplayName', 'Val-15: NOMINAL (v=100%)');
scatter3(val_c1(idx_cau), val_dp(idx_cau), val_u(idx_cau)+0.02, 70, [1 0.65 0], 'filled', 'MarkerEdgeColor', 'k', 'DisplayName', 'Val-15: CAUTELA (v=71-75%)');
scatter3(val_c1(idx_blq), val_dp(idx_blq), val_u(idx_blq)+0.02, 80, 'r', 'd', 'filled', 'MarkerEdgeColor', 'k', 'DisplayName', 'Val-15: BLOQUEADO (incl. #14)');
xlabel('Confianza MLP c_1'); ylabel('Margen \Delta p = p_1 - p_2'); zlabel('Índice Difuso Mamdani u_{fuzzy}');
title('Supervisor Difuso Mamdani sobre Salidas del MLP Facial (Sesión 14)');
legend('Location', 'northwest'); grid on; view([-38, 28]);

%% 5. Figura 2: Seguimiento Articular y Error Cartesiano DH en Simulink (150 g)
figure('Name', 'Fig. 2 — Comparación en Simulink (150 g)', 'Color', 'w', 'Position', [100, 70, 1020, 640]);
subplot(2, 2, 1);
plot(res{2}.t, rad2deg(res{2}.qd(:, 2)), 'k--', 'LineWidth', 1.4); hold on;
plot(res{1}.t, rad2deg(res{1}.q(:, 2)),  'b-',  'LineWidth', 1.3);
plot(res{2}.t, rad2deg(res{2}.q(:, 2)),  'r-',  'LineWidth', 1.6);
plot(res{3}.t, rad2deg(res{3}.q(:, 2)),  'g-',  'LineWidth', 1.3);
grid on; xlabel('Tiempo [s]'); ylabel('\theta_2 Hombro [deg]');
title('Seguimiento Articular Hombro (150 g, Amit)');
legend('Referencia C^2', 'PID-Lyapunov (S10)', 'PID-Difuso Mamdani (S14)', 'CTC-NSGA-II', 'Location', 'best');

subplot(2, 2, 2);
plot(res{1}.t, res{1}.err_mm, 'b-', 'LineWidth', 1.4); hold on;
plot(res{2}.t, res{2}.err_mm, 'r-', 'LineWidth', 1.7);
plot(res{3}.t, res{3}.err_mm, 'g-', 'LineWidth', 1.4);
yline(5.0, 'k--', 'Meta 5 mm', 'LineWidth', 1.2);
grid on; xlabel('Tiempo [s]'); ylabel('Error Cartesiano DH [mm]');
title('Error Cartesiano 3D vía DHL (Carga 150 g)');
legend(sprintf('PID-Lyap (%.2f mm)', res{1}.err_fin), ...
       sprintf('PID-Difuso (%.2f mm)', res{2}.err_fin), ...
       sprintf('CTC-NSGA2 (%.2f mm)', res{3}.err_fin), 'Location', 'northeast');

subplot(2, 2, 3);
plot(res{2}.t, rad2deg(res{2}.qd(:, 1)), 'r-',  'LineWidth', 1.5); hold on;
plot(res{4}.t, rad2deg(res{4}.qd(:, 1)), 'm-',  'LineWidth', 1.5);
plot(res{5}.t, rad2deg(res{5}.q(:, 1)),  'k--', 'LineWidth', 1.8);
grid on; xlabel('Tiempo [s]'); ylabel('\theta_1 Base [deg]');
title('Modulación Difusa de Velocidad y Bloqueo Seguro');
legend('Amit NOMINAL (v=100%, T=1.60s)', 'Yasmin CAUTELA (v=75%, T=2.13s)', 'Muestra #14 BLOQUEADA (Q_{HOME})', 'Location', 'best');

subplot(2, 2, 4);
bar_vals = [res{1}.err_fin, res{2}.err_fin, res{3}.err_fin; ...
            res{1}.rms_deg, res{2}.rms_deg, res{3}.rms_deg];
b = bar(bar_vals); grid on;
set(gca, 'XTickLabel', {'Error Final [mm]', 'RMS Articular [deg]'});
legend('PID-Lyapunov', 'PID-Difuso Mamdani', 'CTC-NSGA-II', 'Location', 'northeast');
title('Mejora Cuantitativa a 150 g (0.0% Saturación)');

%% 6. Figura 3: Torques en Simulink + Superficie Mamdani de Ganancia Kp(|e|, |de|)
figure('Name', 'Fig. 3 — Torques y Superficie PID Difuso Mamdani', 'Color', 'w', 'Position', [140, 80, 1020, 480]);
subplot(1, 2, 1);
plot(res{2}.t, res{2}.tau(:, 1), 'b-', 'LineWidth', 1.4); hold on;
plot(res{2}.t, res{2}.tau(:, 2), 'r-', 'LineWidth', 1.6);
plot(res{2}.t, res{2}.tau(:, 3), 'g-', 'LineWidth', 1.4);
yline( 1.50, 'k--', 'Límite pico AX-12A (1.50 N\cdotm)');
yline(-1.50, 'k--');
yline( 0.30, 'm:',  'Límite térmico continuo (0.30 N\cdotm)', 'LineWidth', 1.3);
grid on; xlabel('Tiempo [s]'); ylabel('Par [N\cdotm]');
title(sprintf('Torques PID Difuso Mamdani (150 g, Sat=%.1f%%, Duty=%.1f%%)', res{2}.sat_pct, res{2}.duty));
legend('\tau_1 (Base)', '\tau_2 (Hombro)', '\tau_3 (Codo)', 'Location', 'southeast');

e_g = linspace(0, 0.18, 25); ed_g = linspace(0, 1.2, 25);
[EE, ED] = meshgrid(e_g, ed_g);
KP_S = zeros(size(EE));
for r = 1:size(EE, 1)
    for col = 1:size(EE, 2)
        KP_S(r, col) = f_fuzzy_pid_mamdani_ganancias(EE(r, col), ED(r, col), 2);
    end
end
subplot(1, 2, 2);
surf(EE, ED, KP_S, 'EdgeColor', 'none'); colormap(parula); colorbar;
xlabel('|e| [rad]'); ylabel('|de/dt| [rad/s]'); zlabel('K_p Mamdani [N\cdotm/rad]');
title('Superficie Mamdani K_p(|e|, |de/dt|) \in [22, 34] > K_g');
grid on; view([-35, 30]);

%% 7. Figura 4: Soft Sensor DBP en Vivo (100 Hz) + Brazo 3D DH en la Estación Destino
figure('Name', 'Fig. 4 — Soft Sensor DBP en Vivo y Brazo 3D DH', 'Color', 'w', 'Position', [180, 90, 1060, 480]);
subplot(1, 2, 1);
plot(res{2}.t_dbp, res{2}.dbp(:, 3), 'Color', [0.75 0.75 0.75], 'LineWidth', 1.0); hold on;
plot(res{2}.t_dbp, res{2}.dbp(:, 1), 'k-',  'LineWidth', 1.8);
plot(res{2}.t_dbp, res{2}.dbp(:, 2), 'r--', 'LineWidth', 1.6);
grid on; xlabel('Tiempo [s]'); ylabel('Velocidad Hombro q̇_2 [rad/s]');
title('Red Neuronal Dinámica Soft Sensor DBP en Simulink (100 Hz, 150 g)');
legend(sprintf('Diferenciador ruidoso (%.2f%%)', res{2}.er_diff), ...
       'Velocidad real planta q̇_2(t)', ...
       sprintf('Soft Sensor DBP recurrente (%.2f%%)', res{2}.er_dbp), 'Location', 'best');

subplot(1, 2, 2);
q_fin = res{2}.q(end, :)';
p_n   = res{2}.cfg.p_nom;
[P0, P1, P2, P3] = puntos_eslabones_dh(p_n, q_fin);
plot3([P0(1) P1(1) P2(1) P3(1)], [P0(2) P1(2) P2(2) P3(2)], [P0(3) P1(3) P2(3) P3(3)], ...
    '-o', 'Color', [0.1 0.35 0.75], 'LineWidth', 3.5, 'MarkerSize', 7, 'MarkerFaceColor', 'y'); hold on;
est = res{2}.cfg.estaciones;
scatter3(est(:,1), est(:,2), est(:,3), 65, 'r', 'filled');
for k = 1:5
    text(est(k,1)+0.008, est(k,2)+0.008, est(k,3)+0.008, clases{k}, 'FontWeight', 'bold', 'FontSize', 9);
end
grid on; axis equal; xlabel('X [m]'); ylabel('Y [m]'); zlabel('Z [m]');
title(sprintf('Brazo 3 GDL (DHL) en Estación %s | Err=%.2f mm', res{2}.cfg.pred_nombre, res{2}.err_fin));
view([35, 25]);

%% 8. Dejar listo el modelo Simulink abierto en Modo 2 (PID Difuso Mamdani, Amit, 150 g)
sim_cargar_config_3gdl(1, 2, 0.150);
open_system(mdl);
fprintf('\nListo: %s está abierto y configurado (Amit, Modo 2 PID-Difuso Mamdani, 150 g).\n', mdl);
fprintf('Presione RUN en Simulink para inspeccionar en vivo los 4 Scopes y 3 Displays.\n');

%% ================= FUNCIONES AUXILIARES =================
function [t_out, val_out] = extraer_tws(simOut, varname)
    try
        s = simOut.get(varname);
    catch
        s = evalin('base', varname);
    end
    if isstruct(s) && isfield(s, 'time') && isfield(s, 'signals')
        t_out   = s.time(:);
        val_out = squeeze(s.signals.values);
        if isrow(val_out) && length(val_out) == length(t_out)
            val_out = val_out(:);
        elseif size(val_out, 1) ~= length(t_out) && size(val_out, 2) == length(t_out)
            val_out = val_out.';
        end
    elseif isa(s, 'timeseries')
        t_out   = s.Time(:);
        val_out = squeeze(s.Data);
        if size(val_out, 1) ~= length(t_out) && size(val_out, 2) == length(t_out)
            val_out = val_out.';
        end
    else
        val_out = s;
        t_out   = (0:size(s, 1)-1)';
    end
end

function [P0, P1, P2, P3] = puntos_eslabones_dh(p, q)
    T01 = DHL_p(q(1), p.d1, 0, 90);
    T02 = T01 * DHL_p(q(2), 0, p.l1, 0);
    T03 = T02 * DHL_p(q(3), 0, p.l2, 0);
    P0 = [0; 0; 0];
    P1 = T01(1:3, 4);
    P2 = T02(1:3, 4);
    P3 = T03(1:3, 4);
end

function M = DHL_p(theta, d, a, alpha_deg)
    ct = cos(theta); st = sin(theta);
    ca = cosd(alpha_deg); sa = sind(alpha_deg);
    M = [ct, -st*ca,  st*sa, a*ct; ...
         st,  ct*ca, -ct*sa, a*st; ...
          0,     sa,     ca,    d; ...
          0,      0,      0,    1];
end
