function q2_meas = f_ruido_encoder_dbp(u)
% F_RUIDO_ENCODER_DBP  Simula lectura del encoder Dynamixel AX-12A (sigma = 0.0005 rad)
%   a 100 Hz sin dependencias de toolboxes de procesamiento de señales.
%   Entrada u (2x1): [q2; t]
%   Salida q2_meas (1x1): posición medida con ruido determinista reproducible

    cfg = evalin('base', 'SIM_CFG');
    q2  = u(1);
    t   = u(2);

    nv  = cfg.dbp.noise_vec;
    idx = round(t / cfg.dbp.Ts) + 1;
    idx = max(1, min(length(nv), idx));

    q2_meas = q2 + nv(idx);
end
