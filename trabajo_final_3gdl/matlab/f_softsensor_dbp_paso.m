function y = f_softsensor_dbp_paso(u)
% F_SOFTSENSOR_DBP_PASO  Un paso recurrente de la Red Neuronal Dinámica Soft Sensor DBP
%   Fiel a Softsensor2.m (Sesión 14: Dynamic Backpropagation, Sigmoidea 2 adaptable a, c).
%   Se ejecuta a 100 Hz (Ts = 0.01 s) dentro de Simulink con estado recurrente explícito
%   en un bloque Unit Delay (x_rec_prev).
%
%   Entrada u (4x1): [x_rec_prev; q2_meas; q2_prev; tau2_prev]
%   Salida  y (3x1): [x_rec_next; dq2_hat_dbp; dq2_hat_diff]

    cfg = evalin('base', 'SIM_CFG');
    dbp = cfg.dbp;

    x_rec_prev = u(1);
    q2_meas    = u(2);
    q2_prev    = u(3);
    tau2_prev  = u(4);

    dq_inc = q2_meas - q2_prev;
    dq2_hat_diff = dq_inc / dbp.Ts;

    % Vector de entrada normalizado [x_rec(k-1); dq2/kdq; q2(k-1)/kq; tau2(k-1)/kt; 1]
    in_red = [x_rec_prev; dq_inc / dbp.kdq; q2_prev / dbp.kq; tau2_prev / dbp.kt; 1.0];

    m = dbp.v' * in_red;
    a_safe = max(dbp.a, 0.25);
    arg = max(-20.0, min(20.0, -(m - dbp.c) ./ a_safe));
    n = 2.0 ./ (1.0 + exp(arg)) - 1.0;  % Sigmoidea Tipo 2 adaptable (a, c)
    out_norm = dbp.w' * n;

    x_rec_next  = max(-2.5, min(2.5, out_norm));
    dq2_hat_dbp = out_norm * dbp.kv;

    y = [x_rec_next; dq2_hat_dbp; dq2_hat_diff];
end
