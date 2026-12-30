function y = f_trayectoria_3gdl(t)
% F_TRAYECTORIA_3GDL  Bloque Simulink generador de trayectoria quíntica C2
%   Entrada:  t (escalar, tiempo actual [s])
%   Salida:   y (9x1) = [qd(3); dqd(3); ddqd(3)] en radianes, rad/s, rad/s^2
%   Si el Supervisor Difuso Mamdani bloqueó el rostro (autorizado == 0),
%   mantiene la referencia estacionaria en Q_HOME con velocidad/aceleración nulas.

    cfg = evalin('base', 'SIM_CFG');
    wp  = cfg.wp;
    tt  = cfg.tt;

    if cfg.autorizado == 0 || t <= tt(1)
        qd   = wp(:, 1);
        dqd  = zeros(3, 1);
        ddqd = zeros(3, 1);
    elseif t >= tt(end)
        qd   = wp(:, end);
        dqd  = zeros(3, 1);
        ddqd = zeros(3, 1);
    else
        qd   = wp(:, end);
        dqd  = zeros(3, 1);
        ddqd = zeros(3, 1);
        for k = 1:(length(tt) - 1)
            if t >= tt(k) && t < tt(k + 1)
                T  = tt(k + 1) - tt(k);
                s  = (t - tt(k)) / T;
                dq = wp(:, k + 1) - wp(:, k);
                qd   = wp(:, k) + (10*s^3 - 15*s^4 + 6*s^5) * dq;
                dqd  = ((30*s^2 - 60*s^3 + 30*s^4) / T) * dq;
                ddqd = ((60*s - 180*s^2 + 120*s^3) / (T^2)) * dq;
                break;
            end
        end
    end

    y = [qd; dqd; ddqd];
end
