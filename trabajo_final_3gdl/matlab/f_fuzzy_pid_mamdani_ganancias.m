function [Kp_val, Ki_val, Kv_val] = f_fuzzy_pid_mamdani_ganancias(e_abs, ed_abs, j_idx)
% F_FUZZY_PID_MAMDANI_GANANCIAS  Sintonizador Difuso Mamdani Certificado por Lyapunov
%   Implementación pura en MATLAB (estilo fuzzycarz_modificado.m, Sesión 14, sin toolboxes).
%   Ajusta (Kp, Ki, Kv) en tiempo real manteniendo SIEMPRE la envolvente certificada:
%     Kp in [22.0, 34.0] > Kg (2.0983 N*m/rad a 150 g)
%     Ki in [1.80, 2.40] (refuerza integral en estado cuasi-estacionario)
%     Kv in [0.28, 0.34] > Kv_min_Lyap (0.2505 a 150 g) y dentro de estabilidad ZOH 200 Hz

    en = min(1.0, abs(e_abs)  / 0.15);
    dn = min(1.0, abs(ed_abs) / 1.00);

    % 1. Fusificación (3 conjuntos: Pequeño=1, Medio=2, Grande=3)
    mu_e = [ ...
        trap_mf(en, -0.10, 0.00, 0.10, 0.45), ...
        trap_mf(en,  0.20, 0.50, 0.50, 0.80), ...
        trap_mf(en,  0.55, 0.85, 1.00, 1.10)  ...
    ];
    mu_d = [ ...
        trap_mf(dn, -0.10, 0.00, 0.10, 0.45), ...
        trap_mf(dn,  0.20, 0.50, 0.50, 0.80), ...
        trap_mf(dn,  0.55, 0.85, 1.00, 1.10)  ...
    ];

    % 2. Matrices de reglas Mamdani 3x3 (filas = |e|, cols = |de|)
    %    Consecuentes: 1 = BAJO, 2 = MEDIO, 3 = ALTO
    Reg_Kp = [1, 1, 2;  2, 2, 3;  3, 3, 3];
    Reg_Ki = [3, 2, 1;  3, 2, 1;  2, 1, 1];
    Reg_Kv = [1, 2, 3;  1, 2, 3;  2, 2, 3];

    % 3. Universo normalizado s in [0, 1] y funciones de pertenencia de salida
    s_grid = linspace(0.0, 1.0, 101);
    mf_s = zeros(3, 101);
    mf_s(1, :) = trap_mf_vec(s_grid, -0.10, 0.00, 0.10, 0.45);
    mf_s(2, :) = trap_mf_vec(s_grid,  0.25, 0.50, 0.50, 0.75);
    mf_s(3, :) = trap_mf_vec(s_grid,  0.55, 0.90, 1.00, 1.10);

    % 4. Inferencia Mamdani MIN-MAX
    mu_kp = zeros(1, 101);
    mu_ki = zeros(1, 101);
    mu_kv = zeros(1, 101);
    for ie = 1:3
        for id = 1:3
            w_reg = min(mu_e(ie), mu_d(id));
            if w_reg > 0.0
                mu_kp = max(mu_kp, min(w_reg, mf_s(Reg_Kp(ie, id), :)));
                mu_ki = max(mu_ki, min(w_reg, mf_s(Reg_Ki(ie, id), :)));
                mu_kv = max(mu_kv, min(w_reg, mf_s(Reg_Kv(ie, id), :)));
            end
        end
    end

    % 5. Defusificación por centroide
    skp = sum(s_grid .* mu_kp) / max(sum(mu_kp), 1e-12);
    ski = sum(s_grid .* mu_ki) / max(sum(mu_ki), 1e-12);
    skv = sum(s_grid .* mu_kv) / max(sum(mu_kv), 1e-12);

    % 6. Mapeo a la envolvente certificada por Lyapunov y ZOH 200 Hz
    %    Eje 3 posee menor inercia (M33 = 0.001568 kg*m^2) -> margen ZOH más conservador
    if j_idx < 3
        Kp_val = 22.0 + 12.0 * skp;
        Kv_val = 0.28 + 0.04 * skv;
    else
        Kp_val = 22.0 + 6.0 * skp;
        Kv_val = 0.28;
    end
    Ki_val = 1.80 + 0.60 * ski;
end

function mu = trap_mf(x, a, b, c, d)
    if x <= a || x >= d
        mu = 0.0;
    elseif x >= b && x <= c
        mu = 1.0;
    elseif x < b
        mu = (x - a) / max(b - a, 1e-12);
    else
        mu = (d - x) / max(d - c, 1e-12);
    end
end

function mu = trap_mf_vec(x, a, b, c, d)
    mu = zeros(size(x));
    idx_mid = (x >= b) & (x <= c);
    idx_up  = (x > a)  & (x < b);
    idx_dn  = (x > c)  & (x < d);
    mu(idx_mid) = 1.0;
    mu(idx_up)  = (x(idx_up) - a) / max(b - a, 1e-12);
    mu(idx_dn)  = (d - x(idx_dn)) / max(d - c, 1e-12);
end
