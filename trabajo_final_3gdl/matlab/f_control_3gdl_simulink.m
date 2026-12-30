function y = f_control_3gdl_simulink(u)
% F_CONTROL_3GDL_SIMULINK  Controlador conmutable 3 GDL para Simulink (ZOH 200 Hz)
%   Entrada u (18x1): [qd(3); dqd(3); ddqd(3); q(3); dq(3); e_int(3)]
%   Salida  y  (6x1): [tau_cmd(3); de_int(3)]
%   Modos seleccionados vía SIM_CFG.modo_ctrl:
%     1 = PID No Lineal Certificado por Lyapunov (Sesión 10: Kp=22, Ki=1.8, Kv=0.28 + g(q))
%     2 = PID Difuso Mamdani-Lyapunov (Sesión 14 + Sesión 10, reglas puras Mamdani)
%     3 = CTC-PID Robusto Optimizado con NSGA-II (Trabajo Final)

    cfg  = evalin('base', 'SIM_CFG');
    p    = cfg.p_nom;
    modo = cfg.modo_ctrl;

    qd    = u(1:3);
    dqd   = u(4:6);
    ddqd  = u(7:9);
    q     = u(10:12);
    dq    = u(13:15);
    e_int = u(16:18);

    e  = qd  - q;
    ed = dqd - dq;

    % Vector de gravedad nominal g(q)
    c2  = cos(q(2));
    c23 = cos(q(2) + q(3));
    gv  = [0; ...
           (p.m2 + p.m3) * p.l1 * p.g * c2 + p.m3 * p.l2 * p.g * c23; ...
           p.m3 * p.l2 * p.g * c23];

    if modo == 1
        % Modo 1: PID No Lineal Certificado por Lyapunov (Sesión 10)
        lim = 0.35;
        e_int_c = max(-lim, min(lim, e_int));
        de_int  = tanh(4.0 * e) / 4.0;
        tau_cmd = 22.0 * e + 1.8 * e_int_c + 0.28 * ed + gv;

    elseif modo == 2
        % Modo 2: PID Difuso Mamdani-Lyapunov (Sesión 14 + Sesión 10)
        lim = 0.45;
        e_int_c = max(-lim, min(lim, e_int));
        de_int  = tanh(4.0 * e) / 4.0;
        Kp_v = zeros(3, 1);
        Ki_v = zeros(3, 1);
        Kv_v = zeros(3, 1);
        for j = 1:3
            [Kp_v(j), Ki_v(j), Kv_v(j)] = f_fuzzy_pid_mamdani_ganancias(abs(e(j)), abs(ed(j)), j);
        end
        tau_cmd = Kp_v .* e + Ki_v .* e_int_c + Kv_v .* ed + gv;

    else
        % Modo 3: Par Calculado CTC-PID Robusto NSGA-II
        lim = 0.50;
        e_int_c = max(-lim, min(lim, e_int));
        de_int  = e;

        c3  = cos(q(3)); s2 = sin(q(2)); s3 = sin(q(3)); s23 = sin(q(2) + q(3));
        r3  = p.l1 * c2 + p.l2 * c23;
        m11 = p.I1 + p.m2 * p.l1^2 * c2^2 + p.m3 * r3^2;
        m22 = p.m2 * p.l1^2 + p.m3 * (p.l1^2 + p.l2^2 + 2 * p.l1 * p.l2 * c3);
        m23 = p.m3 * (p.l2^2 + p.l1 * p.l2 * c3);
        m33 = p.m3 * p.l2^2;
        M   = [m11, 0, 0; 0, m22, m23; 0, m23, m33];

        dm11_2 = -2 * p.m2 * p.l1^2 * c2 * s2 - 2 * p.m3 * r3 * (p.l1 * s2 + p.l2 * s23);
        dm11_3 = -2 * p.m3 * r3 * (p.l2 * s23);
        h      = -p.m3 * p.l1 * p.l2 * s3;
        C = [ 0.5*(dm11_2*dq(2) + dm11_3*dq(3)), 0.5*dm11_2*dq(1), 0.5*dm11_3*dq(1); ...
             -0.5*dm11_2*dq(1),                  h*dq(3),          h*(dq(2) + dq(3)); ...
             -0.5*dm11_3*dq(1),                 -h*dq(2),          0 ];

        g_nsga = cfg.g_nsga;
        Kp = g_nsga(1:3)';
        Ki = g_nsga(4:6)';
        Kv = g_nsga(7:9)';
        tau_cmd = M * (ddqd + Kp .* e + Ki .* e_int_c + Kv .* ed) + C * dq + gv + p.Fv .* dqd;
    end

    % Anti-windup condicional sobre la derivada del integrador
    for j = 1:3
        if (e_int(j) >= lim && de_int(j) > 0) || (e_int(j) <= -lim && de_int(j) < 0)
            de_int(j) = 0.0;
        end
    end

    y = [tau_cmd; de_int];
end
