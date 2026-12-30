%% ========================================================================
%  Demo_Animacion_5_Rostros_Simulink.m
%  Demostración Visual Animada en Vivo (MATLAB Online + Simulink):
%    Reconoce los rostros reales NO VISTOS de los 5 integrantes del Grupo 2
%    (MLP 25-12-5 + Supervisor Difuso Mamdani) y anima en 3D el brazo de 3 GDL
%    movilizándose por SIMULINK (carga real 150 g) hacia los 5 puntos/estaciones:
%       1) Amit       -> Home -> Pick (B) -> Estación 1 (Amit)
%       2) Franklin   -> Home -> Pick (B) -> Estación 2 (Franklin)
%       3) José Luis  -> Home -> Pick (B) -> Estación 3 (José Luis)
%       4) Raquel     -> Home -> Pick (B) -> Estación 4 (Raquel)
%       5) Yasmín     -> Home -> Pick (B) -> Estación 5 (Yasmín, modo CAUTELA)
%       6) Ambiguo #14 / Desconocido -> BLOQUEADO EN HOME (0 movimiento)
%
%  100% compatible con MATLAB Online (0 toolboxes pagos).
%  Uso: situarse en la carpeta matlab/ y ejecutar:
%       >> Demo_Animacion_5_Rostros_Simulink
%  Grupo 2 — Maestría en Inteligencia Artificial (UNI, MIA-401)
%% ========================================================================
clear; clc; close all;

this_dir = fileparts(mfilename('fullpath'));
if ~isempty(this_dir)
    addpath(this_dir);
end

%% Configuración rápida de la demo en vivo
MODO_CTRL = 2;      % 1 = PID-Lyapunov | 2 = PID-Difuso Mamdani | 3 = CTC-PID NSGA-II
CARGA_KG  = 0.150;  % Carga real en efector [kg] (150 g)
PASO_ANIM = 8;      % Submuestreo de frames para animación fluida en MATLAB Online
PAUSA_FRM = 0.025;  % Pausa por frame [s]
PAUSA_EST = 1.00;   % Pausa al llegar a cada estación [s]

modos_txt = {'Modo 1: PID-Lyapunov (S10)', ...
             'Modo 2: PID-Difuso Mamdani (S14)', ...
             'Modo 3: CTC-PID NSGA-II'};

%% Localizar imágenes reales del equipo (validación no vista)
img_root = fullfile(this_dir, '..', 'data', 'imagenes_seleccionadas');
if ~isfolder(img_root)
    img_root = fullfile(pwd, '..', 'data', 'imagenes_seleccionadas');
end
if ~isfolder(img_root)
    img_root = fullfile(pwd, 'data', 'imagenes_seleccionadas');
end

% Secuencia: 1 foto NO VISTA por cada uno de los 5 integrantes + 1 caso bloqueado
% {idx_en_Z_val, etiqueta_titulo, ruta_relativa_foto}
secuencia = { ...
     3, '1/5 · AMIT FLORES',       fullfile('Amit',      'Amit_09.jpg');      ...
     6, '2/5 · FRANKLIN ALEGRÍA',  fullfile('Franklin',  'Franklin_09.jpg');  ...
     9, '3/5 · JOSÉ LUIS ESPINOZA',fullfile('Jose_Luis', 'Jose_Luis_09.jpg'); ...
    10, '4/5 · RAQUEL MEDIANERO',  fullfile('Raquel',    'Raquel_03.jpg');    ...
    13, '5/5 · YASMÍN URREGO',     fullfile('Yasmin',    'Yasmin_03.jpg');    ...
    14, 'SEGURIDAD · MUESTRA #14', fullfile('Yasmin',    'Yasmin_06.jpg')     ...
};

clases_lbl = {'Amit', 'Franklin', 'José Luis', 'Raquel', 'Yasmín'};
colores_est = [ ...
    0.12 0.47 0.71; ... % Amit (azul)
    0.17 0.63 0.17; ... % Franklin (verde)
    0.84 0.15 0.16; ... % José Luis (rojo)
    0.58 0.40 0.74; ... % Raquel (morado)
    0.95 0.55 0.05  ... % Yasmín (naranja)
];

%% Asegurar que el modelo Simulink esté cargado
mdl = 'Sistema_Integrado_3GDL_Simulink';
sim_cargar_config_3gdl(3, MODO_CTRL, CARGA_KG);
try
    load_system(mdl);
catch
    fprintf('Construyendo %s nativamente...\n', mdl);
    Construir_Simulink_3GDL_Integrado();
end

%% Pre-simular los 6 casos en Simulink para que la animación 3D sea 100% fluida
fprintf('=============================================================================\n');
fprintf('  DEMO ANIMADA: 5 ROSTROS -> 5 ESTACIONES EN SIMULINK (%s, %d g)\n', ...
    modos_txt{MODO_CTRL}, round(CARGA_KG*1000));
fprintf('=============================================================================\n');
fprintf('%-24s | %-10s | %5s | %5s | %-9s | %7s | %5s\n', ...
    'Caso (Foto No Vista)', 'Predicho', 'Conf', 'u_Fuz', 'Decisión', 'Err[mm]', 'Sat%');
fprintf('%s\n', repmat('-', 1, 82));

n_casos = size(secuencia, 1);
sim_data = cell(n_casos, 1);

for c = 1:n_casos
    idx_m = secuencia{c, 1};
    cfg = sim_cargar_config_3gdl(idx_m, MODO_CTRL, CARGA_KG);
    simOut = sim(mdl, 'ReturnWorkspaceOutputs', 'on');

    [t_q, q_v]      = extraer_tws_local(simOut, 'sim_q');
    [~,   tau_v]    = extraer_tws_local(simOut, 'sim_tau');
    [~,   err_mm_v] = extraer_tws_local(simOut, 'sim_err_mm');
    [~,   dbp_v]    = extraer_tws_local(simOut, 'sim_dbp_cmp');

    % Calcular puntos 3D de la punta a lo largo de la trayectoria real de Simulink
    N = size(q_v, 1);
    xyz_path = zeros(N, 3);
    for k = 1:N
        [~, ~, ~, P3] = puntos_dh_local(cfg.p_nom, q_v(k, :)');
        xyz_path(k, :) = P3';
    end

    sat_pct = 100 * mean(any(abs(tau_v) >= (cfg.p_planta.tau_max' - 1e-4), 2));
    err_fin = err_mm_v(end);

    dq2_r = dbp_v(:, 1); dq2_d = dbp_v(:, 2);
    if norm(dq2_r) > 1e-4
        er_dbp = 100 * norm(dq2_d - dq2_r) / norm(dq2_r);
    else
        er_dbp = 0.0;
    end

    % Cargar imagen real si existe en disco
    fpath = fullfile(img_root, secuencia{c, 3});
    if isfile(fpath)
        img_rgb = imread(fpath);
    else
        img_rgb = uint8(220 * ones(120, 120, 3));
    end

    sim_data{c} = struct('cfg', cfg, 't', t_q, 'q', q_v, 'tau', tau_v, ...
        'err_mm', err_mm_v, 'xyz', xyz_path, 'sat_pct', sat_pct, ...
        'err_fin', err_fin, 'er_dbp', er_dbp, 'img', img_rgb, ...
        'titulo', secuencia{c, 2});

    fprintf('%-24s | %-10s | %5.3f | %5.3f | %-9s | %7.2f | %5.1f\n', ...
        secuencia{c, 2}, cfg.pred_nombre, cfg.c1, cfg.u_fuzzy, cfg.modo_fuzzy, err_fin, sat_pct);
end
fprintf('=============================================================================\n\n');

%% Ventana de Animación 3D en Vivo (Foto + MLP/Difuso + Robot 3 GDL en 5 Estaciones)
fig = figure('Name', 'Demo en Vivo: 5 Rostros -> 5 Estaciones (Simulink 3 GDL)', ...
    'Color', [0.97 0.98 0.99], 'Position', [50, 50, 1220, 680]);

est_xyz  = sim_data{1}.cfg.estaciones; % 5x3 [m]
pick_xyz = [0.160, -0.040, 0.120];     % Punto de recogida Pick (B) [m]
[~, ~, ~, home_xyz] = puntos_dh_local(sim_data{1}.cfg.p_nom, sim_data{1}.cfg.q_home);
home_xyz = home_xyz';

for c = 1:n_casos
    if ~isvalid(fig), break; end
    sd  = sim_data{c};
    cfg = sd.cfg;

    % --- Panel Superior Izquierdo: Foto Real del Integrante ---
    ax_img = subplot(2, 3, 1);
    cla(ax_img);
    image(ax_img, sd.img);
    axis(ax_img, 'image');
    set(ax_img, 'XTick', [], 'YTick', []);
    if cfg.autorizado == 1 && cfg.v_scale >= 0.95
        bcol = [0.08 0.50 0.24]; % Verde NOMINAL
        estado_str = sprintf('AUTORIZADO (%s) · v=100%%', strrep(cfg.pred_nombre,'_',' '));
    elseif cfg.autorizado == 1
        bcol = [0.80 0.45 0.02]; % Ámbar CAUTELA
        estado_str = sprintf('CAUTELA (%s) · v=%.0f%%', strrep(cfg.pred_nombre,'_',' '), 100*cfg.v_scale);
    else
        bcol = [0.75 0.12 0.12]; % Rojo BLOQUEADO
        estado_str = sprintf('BLOQUEADO EN HOME (u=%.2f)', cfg.u_fuzzy);
    end
    title(ax_img, {sd.titulo; estado_str}, 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', bcol);

    % --- Panel Inferior Izquierdo: Probabilidades MLP + Supervisor Difuso ---
    ax_bar = subplot(2, 3, 4);
    cla(ax_bar);
    b = barh(ax_bar, 100 * cfg.probs(:), 'FaceColor', 'flat');
    for j = 1:5
        b.CData(j, :) = colores_est(j, :);
    end
    set(ax_bar, 'YTick', 1:5, 'YTickLabel', clases_lbl, 'YDir', 'reverse', 'FontSize', 9.5);
    xlim(ax_bar, [0 105]); grid(ax_bar, 'on');
    xlabel(ax_bar, 'Probabilidad Softmax MLP [%]');
    title(ax_bar, sprintf('MLP c_1=%.2f | Margen=%.2f | u_{fuzzy}=%.2f', ...
        cfg.c1, cfg.dp, cfg.u_fuzzy), 'FontSize', 10, 'FontWeight', 'bold', 'Color', [0.08 0.20 0.30]);
    xline(ax_bar, 60, '--r', 'Umbral 60%', 'LineWidth', 1.2, 'LabelVerticalAlignment', 'bottom');

    % --- Panel Derecho (2x2 columnas): Animación 3D del Brazo 3 GDL ---
    ax3d = subplot(2, 3, [2 3 5 6]);
    cla(ax3d); hold(ax3d, 'on'); grid(ax3d, 'on');

    % Dibujar mesa base y las 5 estaciones de los integrantes + Pick + Home
    [Xm, Ym] = meshgrid([-0.24 0.28], [-0.24 0.24]);
    surf(ax3d, Xm, Ym, zeros(size(Xm)), 'FaceColor', [0.90 0.93 0.96], ...
        'EdgeColor', [0.78 0.82 0.86], 'FaceAlpha', 0.65);

    scatter3(ax3d, home_xyz(1), home_xyz(2), home_xyz(3), 85, [0.35 0.35 0.35], 's', 'filled');
    text(ax3d, home_xyz(1)+0.01, home_xyz(2), home_xyz(3)+0.018, 'HOME', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.3 0.3 0.3]);

    scatter3(ax3d, pick_xyz(1), pick_xyz(2), pick_xyz(3), 100, [0.95 0.75 0.05], '^', 'filled', 'MarkerEdgeColor', 'k');
    text(ax3d, pick_xyz(1)+0.01, pick_xyz(2)-0.015, pick_xyz(3)+0.018, 'PICK (B)', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.65 0.45 0]);

    for j = 1:5
        sz = 95; lw_m = 1.0;
        if cfg.autorizado == 1 && j == cfg.pred_idx
            sz = 190; lw_m = 2.2; % Resaltar estación activa
        end
        scatter3(ax3d, est_xyz(j,1), est_xyz(j,2), est_xyz(j,3), sz, colores_est(j,:), ...
            'o', 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', lw_m);
        text(ax3d, est_xyz(j,1)+0.01, est_xyz(j,2)+0.01, est_xyz(j,3)+0.018, ...
            sprintf('%d. %s', j, clases_lbl{j}), 'FontSize', 9, 'FontWeight', 'bold', 'Color', colores_est(j,:));
    end

    % Objetos animados del brazo y estela 3D
    h_base  = plot3(ax3d, [0 0], [0 0], [0 cfg.p_nom.d1], '-', 'Color', [0.22 0.25 0.30], 'LineWidth', 7);
    h_link1 = plot3(ax3d, [0 0], [0 0], [0 0], '-o', 'Color', [0.08 0.25 0.48], 'LineWidth', 5.5, 'MarkerSize', 8, 'MarkerFaceColor', [0.95 0.80 0.10]);
    h_link2 = plot3(ax3d, [0 0], [0 0], [0 0], '-o', 'Color', [0.10 0.50 0.65], 'LineWidth', 4.5, 'MarkerSize', 8, 'MarkerFaceColor', [0.95 0.25 0.20]);
    h_trail = plot3(ax3d, NaN, NaN, NaN, '-', 'Color', bcol, 'LineWidth', 2.2);

    xlim(ax3d, [-0.18 0.27]); ylim(ax3d, [-0.23 0.23]); zlim(ax3d, [0.00 0.30]);
    xlabel(ax3d, 'X [m]'); ylabel(ax3d, 'Y [m]'); zlabel(ax3d, 'Z [m]');
    view(ax3d, [42, 26]); axis(ax3d, 'vis3d');

    N = size(sd.q, 1);
    frames = unique([1:PASO_ANIM:N, N]);
    for f_i = 1:length(frames)
        if ~isvalid(fig), break; end
        k = frames(f_i);
        [P0, P1, P2, P3] = puntos_dh_local(cfg.p_nom, sd.q(k, :)');

        set(h_base,  'XData', [P0(1) P1(1)], 'YData', [P0(2) P1(2)], 'ZData', [P0(3) P1(3)]);
        set(h_link1, 'XData', [P1(1) P2(1)], 'YData', [P1(2) P2(2)], 'ZData', [P1(3) P2(3)]);
        set(h_link2, 'XData', [P2(1) P3(1)], 'YData', [P2(2) P3(2)], 'ZData', [P2(3) P3(3)]);
        set(h_trail, 'XData', sd.xyz(1:k, 1), 'YData', sd.xyz(1:k, 2), 'ZData', sd.xyz(1:k, 3));

        title(ax3d, { ...
            sprintf('Simulink 3 GDL (%s · Carga %d g)', modos_txt{MODO_CTRL}, round(CARGA_KG*1000)); ...
            sprintf('t = %.2f s | Error DH = %.2f mm | |\\tau_2| = %.2f N·m | DBP = %.1f%%', ...
                sd.t(k), sd.err_mm(k), abs(sd.tau(k, 2)), sd.er_dbp) ...
            }, 'FontSize', 11, 'FontWeight', 'bold', 'Color', [0.08 0.20 0.30]);

        drawnow;
        pause(PAUSA_FRM);
    end
    pause(PAUSA_EST);
end

fprintf('Animación completa de los 5 rostros y 5 estaciones finalizada.\n');

%% ================= FUNCIONES AUXILIARES LOCALES =================
function [t_out, val_out] = extraer_tws_local(simOut, varname)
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
    else
        t_out   = s.Time(:);
        val_out = squeeze(s.Data);
        if isrow(val_out) && length(val_out) == length(t_out)
            val_out = val_out(:);
        elseif size(val_out, 1) ~= length(t_out) && size(val_out, 2) == length(t_out)
            val_out = val_out.';
        end
    end
end

function [P0, P1, P2, P3] = puntos_dh_local(p, q)
    q1 = q(1); q2 = q(2); q3 = q(3);
    c1 = cos(q1); s1 = sin(q1);
    c2 = cos(q2); s2 = sin(q2);
    c23 = cos(q2 + q3); s23 = sin(q2 + q3);
    P0 = [0; 0; 0];
    P1 = [0; 0; p.d1];
    P2 = [p.l1*c2*c1; p.l1*c2*s1; p.d1 + p.l1*s2];
    r  = p.l1*c2 + p.l2*c23;
    P3 = [r*c1; r*s1; p.d1 + p.l1*s2 + p.l2*s23];
end
