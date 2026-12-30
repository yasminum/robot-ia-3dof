function [u_fuzzy, autorizado, v_scale, modo_str, mu_c, mu_d] = f_fuzzy_supervisor_facial(c1, dp)
% F_FUZZY_SUPERVISOR_FACIAL  Supervisor Difuso Mamdani sobre salidas del MLP facial
%   Implementación pura en MATLAB (fiel a fuzzycarz_modificado.m, Sesión 14, sin toolboxes).
%   Entradas:
%     c1 : confianza máxima del MLP facial en [0, 1]
%     dp : margen de separación (p_top1 - p_top2) en [0, 1]
%   Salidas:
%     u_fuzzy    : índice difuso defusificado por centroide en [0, 1]
%     autorizado : 1 si autoriza el movimiento a la estación, 0 si bloquea en Q_HOME
%     v_scale    : factor de velocidad de la trayectoria quíntica (0.00 o [0.65, 1.00])
%     modo_str   : 'BLOQUEADO', 'CAUTELA' o 'NOMINAL'
%     mu_c, mu_d : grados de pertenencia (1x3) [Baja, Media, Alta]

    % 1. Fusificación (funciones trapezoidales en [0, 1])
    mu_c = [ ...
        trap_mf(c1, -0.10, 0.00, 0.46, 0.62), ... % 1: Confianza Baja
        trap_mf(c1,  0.54, 0.64, 0.72, 0.82), ... % 2: Confianza Media
        trap_mf(c1,  0.74, 0.84, 1.00, 1.10)  ... % 3: Confianza Alta
    ];

    mu_d = [ ...
        trap_mf(dp, -0.10, 0.00, 0.26, 0.42), ... % 1: Margen Bajo
        trap_mf(dp,  0.34, 0.46, 0.56, 0.68), ... % 2: Margen Medio
        trap_mf(dp,  0.58, 0.72, 1.00, 1.10)  ... % 3: Margen Alto
    ];

    % 2. Base de 9 reglas Mamdani (filas = c1 [B,M,A], cols = dp [B,M,A])
    %    Consecuentes: 1 = BLOQUEAR, 2 = CAUTELA, 3 = NOMINAL
    BaseReg = [ ...
        1, 1, 1; ...
        1, 2, 3; ...
        1, 3, 3  ...
    ];

    % 3. Universo de discurso de salida y conjuntos difusos de salida
    u_grid = linspace(0.0, 1.0, 201);
    mf_out = zeros(3, length(u_grid));
    mf_out(1, :) = trap_mf_vec(u_grid, -0.10, 0.00, 0.20, 0.42); % BLOQUEAR
    mf_out(2, :) = trap_mf_vec(u_grid,  0.40, 0.58, 0.68, 0.82); % CAUTELA
    mf_out(3, :) = trap_mf_vec(u_grid,  0.72, 0.86, 1.00, 1.10); % NOMINAL

    % 4. Inferencia Mamdani (implicación MIN, agregación MAX)
    mu_agg = zeros(1, length(u_grid));
    for ic = 1:3
        for id = 1:3
            w_reg = min(mu_c(ic), mu_d(id));
            if w_reg > 0.0
                idx_out = BaseReg(ic, id);
                mu_agg = max(mu_agg, min(w_reg, mf_out(idx_out, :)));
            end
        end
    end

    % 5. Defusificación por Centroide
    denom = sum(mu_agg);
    if denom > 1e-12
        u_fuzzy = sum(u_grid .* mu_agg) / denom;
    else
        u_fuzzy = 0.0;
    end

    % 6. Decisión operacional y modulación continua de velocidad
    if u_fuzzy < 0.55
        autorizado = 0;
        v_scale    = 0.0;
        modo_str   = 'BLOQUEADO';
    elseif u_fuzzy < 0.78
        autorizado = 1;
        v_scale    = 0.65 + 0.35 * ((u_fuzzy - 0.55) / (0.78 - 0.55));
        modo_str   = 'CAUTELA';
    else
        autorizado = 1;
        v_scale    = 1.00;
        modo_str   = 'NOMINAL';
    end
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
