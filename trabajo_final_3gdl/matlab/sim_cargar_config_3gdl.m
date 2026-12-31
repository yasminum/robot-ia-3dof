function cfg = sim_cargar_config_3gdl(idx_muestra, modo_ctrl, carga_kg)
% SIM_CARGAR_CONFIG_3GDL  Inicializa SIM_CFG en el Workspace base para Simulink
%   Integra:
%     - Parámetros físicos del brazo 3 GDL (Conejo Benítez, 2021)
%     - Inferencia Facial MLP (25-12-5) sobre las 15 muestras no vistas (o OOD si idx=0)
%     - Supervisor Difuso Mamdani (Autorización + Modulación de Velocidad)
%     - Planificación de Waypoints Quínticos C2 por cinemática inversa exacta
%     - Pesos entrenados de la Red Neuronal Dinámica Soft Sensor DBP
%     - Ganancias NSGA-II (Modo 3)
%
%   Uso:
%     cfg = sim_cargar_config_3gdl(idx_muestra, modo_ctrl, carga_kg)
%       idx_muestra : 1..15 (foto de validación no vista) o 0 (patrón desconocido OOD)
%       modo_ctrl   : 1 = PID No Lineal Lyapunov
%                     2 = PID Difuso Mamdani-Lyapunov
%                     3 = CTC-PID Robusto NSGA-II
%       carga_kg    : carga útil en efector (ej. 0.0, 0.050, 0.150)

    if nargin < 1, idx_muestra = 1;     end
    if nargin < 2, modo_ctrl   = 2;     end
    if nargin < 3, carga_kg    = 0.150; end

    % Localizar carpeta data/datos_matlab relativa a este archivo
    this_dir = fileparts(mfilename('fullpath'));
    data_dir = fullfile(this_dir, '..', 'data', 'datos_matlab');
    if ~isfolder(data_dir)
        data_dir = fullfile(pwd, 'data', 'datos_matlab');
    end
    if ~isfolder(data_dir)
        data_dir = fullfile(pwd, '..', 'data', 'datos_matlab');
    end

    % 1. Parámetros físicos nominales y de planta con carga real
    p_nom.d1 = 0.079; p_nom.l1 = 0.113; p_nom.l2 = 0.140;
    p_nom.m1 = 0.147; p_nom.m2 = 0.116; p_nom.m3 = 0.080;
    p_nom.I1 = 2.0e-4; p_nom.I2 = 0.0; p_nom.I3 = 0.0;
    p_nom.g  = 9.81;
    p_nom.Fv = [0.1772; 0.2428; 0.2428];
    p_nom.tau_max  = [1.80; 1.50; 1.50];
    p_nom.tau_cont = [0.36; 0.30; 0.30];

    p_planta = p_nom;
    p_planta.m3 = p_nom.m3 + carga_kg;

    % 2. Estaciones de los 5 integrantes (coordenadas cartesianas [m]) y Q_HOME
    clases = {'Amit', 'Franklin', 'Jose_Luis', 'Raquel', 'Yasmin'};
    estaciones_xyz = [ ...
         0.175,  0.090, 0.150; ... % 1: Amit
         0.175, -0.090, 0.150; ... % 2: Franklin
         0.090,  0.175, 0.165; ... % 3: Jose_Luis
        -0.090,  0.175, 0.165; ... % 4: Raquel
         0.090, -0.175, 0.150  ... % 5: Yasmin
    ];
    q_home = [0.0; 0.65; -0.75];
    pick_xyz = [0.160; -0.040; 0.120];

    % 3. Cargar modelo facial MLP unificado y evaluar muestra seleccionada
    Z_val = readmatrix(fullfile(data_dir, 'Z_val_pca24.csv'));
    Y_val = readmatrix(fullfile(data_dir, 'Y_val_orig.csv'));
    v_fac = readmatrix(fullfile(data_dir, 'pesos_v_unificado.csv'));
    w_fac = readmatrix(fullfile(data_dir, 'pesos_w_unificado.csv'));

    if idx_muestra == 0
        % Rostro externo no registrado (desconocido real)
        ext_csv = fullfile(data_dir, 'z_desconocido_externo.csv');
        if isfile(ext_csv)
            z_in = readmatrix(ext_csv);
            z_in = z_in(1, 1:24);
        else
            z_in = zeros(1, 24);
        end
        real_nombre = 'Desconocido_Externo';
    else
        idx_c = max(1, min(size(Z_val, 1), round(idx_muestra)));
        z_in = Z_val(idx_c, :);
        [~, real_idx] = max(Y_val(idx_c, :));
        real_nombre = clases{real_idx};
    end

    [pred_idx, pred_nombre, probs, c1, dp] = f_reconocer_rostro_mlp(z_in, v_fac, w_fac, clases);
    [u_fuzzy, autorizado, v_scale, modo_fuzzy, mu_c, mu_d] = f_fuzzy_supervisor_facial(c1, dp);

    % 4. Planificación de trayectoria quíntica C2 según decisión difusa
    if autorizado == 1
        dur = 1.60 / max(v_scale, 0.50);
        q_pick  = ik_3gdl(p_nom, pick_xyz, -1);
        q_place = ik_3gdl(p_nom, estaciones_xyz(pred_idx, :)', -1);
        wp = [q_home, q_pick, q_place];
        tt = [0.0, 0.45 * dur, dur];
        T_sim = round((dur + 0.35) / 0.01) * 0.01;
    else
        wp = [q_home, q_home, q_home];
        tt = [0.0, 0.72, 1.60];
        T_sim = 1.95;
    end

    % Gravedad en Q_HOME (condición inicial limpia para Unit Delay de tau2 en DBP)
    c2h  = cos(q_home(2));
    c23h = cos(q_home(2) + q_home(3));
    tau2_home = (p_planta.m2 + p_planta.m3) * p_planta.l1 * p_planta.g * c2h ...
              + p_planta.m3 * p_planta.l2 * p_planta.g * c23h;

    % 5. Cargar pesos de Red Neuronal Dinámica Soft Sensor DBP
    dbp.v = readmatrix(fullfile(data_dir, 'softsensor_dbp_v.csv'));
    dbp.w = readmatrix(fullfile(data_dir, 'softsensor_dbp_w.csv')); dbp.w = dbp.w(:);
    dbp.c = readmatrix(fullfile(data_dir, 'softsensor_dbp_c.csv')); dbp.c = dbp.c(:);
    dbp.a = readmatrix(fullfile(data_dir, 'softsensor_dbp_a.csv')); dbp.a = dbp.a(:);
    sc    = readmatrix(fullfile(data_dir, 'softsensor_dbp_scales.csv'));
    dbp.kq  = sc(1);
    dbp.kdq = sc(2);
    dbp.kt  = sc(3);
    dbp.kv  = sc(4);
    dbp.noise_vec = readmatrix(fullfile(data_dir, 'encoder_noise_ax12a.csv'));
    dbp.noise_vec = dbp.noise_vec(:);
    dbp.Ts = 0.01;

    % 6. Cargar ganancias NSGA-II
    nsga_path = fullfile(data_dir, 'ganancias_nsga2.csv');
    if isfile(nsga_path)
        g_nsga = readmatrix(nsga_path);
    else
        g_nsga = [1150 1280 1220 1800 2200 2100 72 82 78];
    end

    % 7. Empaquetar estructura SIM_CFG y publicar en Workspace base
    cfg.p_nom       = p_nom;
    cfg.p_planta    = p_planta;
    cfg.carga_kg    = carga_kg;
    cfg.modo_ctrl   = modo_ctrl;
    cfg.clases      = clases;
    cfg.estaciones  = estaciones_xyz;
    cfg.q_home      = q_home;
    cfg.tau2_home   = tau2_home;
    cfg.wp          = wp;
    cfg.tt          = tt;
    cfg.T_sim       = T_sim;
    cfg.idx_muestra = idx_muestra;
    cfg.real_nombre = real_nombre;
    cfg.pred_idx    = pred_idx;
    cfg.pred_nombre = pred_nombre;
    cfg.probs       = probs;
    cfg.c1          = c1;
    cfg.dp          = dp;
    cfg.u_fuzzy     = u_fuzzy;
    cfg.autorizado  = autorizado;
    cfg.v_scale     = v_scale;
    cfg.modo_fuzzy  = modo_fuzzy;
    cfg.mu_c        = mu_c;
    cfg.mu_d        = mu_d;
    cfg.dbp         = dbp;
    cfg.g_nsga      = g_nsga(:)';

    assignin('base', 'SIM_CFG', cfg);
end

function q = ik_3gdl(p, xyz, elbow)
    rho = hypot(xyz(1), xyz(2));
    zz  = xyz(3) - p.d1;
    D = max(-1.0, min(1.0, (rho^2 + zz^2 - p.l1^2 - p.l2^2) / (2 * p.l1 * p.l2)));
    q3 = atan2(sign(elbow) * sqrt(max(0.0, 1.0 - D^2)), D);
    q2 = atan2(zz, rho) - atan2(p.l2 * sin(q3), p.l1 + p.l2 * cos(q3));
    q1 = atan2(xyz(2), xyz(1));
    q  = [q1; q2; q3];
end
