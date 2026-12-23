%% principal_verificacion_10_controladores.m
% Verificación independiente en MATLAB (sin dependencias externas, usando readmatrix moderno):
%  - Cinemática Directa Denavit-Hartenberg (DHL) e Inversa
%  - Dinámica Euler-Lagrange exacta (Conejo Benítez 2021: m1=0.147, m2=0.116, m3=0.080)
%  - Certificación de Lyapunov (Sesión 10: Kg, M_min, M_max, Kv_min sin depender de Fv)
%  - Simulación de los 10 controladores en lazo cerrado (ZOH 200 Hz + RK4)
%  - Comparación cruzada opcional contra CSV de Python vía readmatrix()

clear; clc; close all;

%% 1. Parámetros físicos exactos (Conejo Benítez, 2021)
p.d1 = 0.079; p.l1 = 0.113; p.l2 = 0.140;
p.m1 = 0.147; p.m2 = 0.116; p.m3 = 0.080;
p.I1 = 2.0e-4; p.I2 = 0.0; p.I3 = 0.0;
p.g  = 9.81;
p.Fv = [0.1772; 0.2428; 0.2428];
p.tau_max  = [1.80; 1.50; 1.50];
p.tau_cont = [0.36; 0.30; 0.30];

%% 2. Certificación formal de Lyapunov (Sesión 10: 0 g, 50 g y 150 g SIN fricción Fv)
fprintf('=== CERTIFICACION DE LYAPUNOV (Kp=22, Ki=1.8, Kv=0.28) ===\n');
Kp_lyap = 22.0; Ki_lyap = 1.8; Kv_lyap = 0.28;
grid_q = linspace(-pi, pi, 41);
for pay = [0.0, 0.05, 0.15]
    pp = p; pp.m3 = p.m3 + pay;
    Kg = 3 * ((pp.m2 + pp.m3)*pp.l1 + pp.m3*pp.l2) * pp.g;
    M_min = inf; M_max = -inf;
    for q2 = grid_q
        for q3 = grid_q
            ev = eig(matriz_inercia(pp, [0; q2; q3]));
            M_min = min(M_min, min(ev));
            M_max = max(M_max, max(ev));
        end
    end
    Kv_min = (M_max^2 * Ki_lyap) / ((Kp_lyap - Kg) * M_min);
    fprintf('Carga %3d g | Kg=%.4f < Kp=%.1f | Kv_min=%.4f < Kv=%.2f | CUMPLE SIN Fv: %s\n', ...
        round(pay*1000), Kg, Kp_lyap, Kv_min, Kv_lyap, string(Kv_lyap > Kv_min));
end

%% 3. Simulación de los 10 controladores (Nominal + Carga 150 g)
q_home  = [0.0; 0.65; -0.75];
q_pick  = cinematica_inversa(p, [0.160; -0.040; 0.120], -1);
q_place = cinematica_inversa(p, [0.175;  0.090; 0.150], -1);
wp = [q_home, q_pick, q_place];
tt_wp = [0.0, 0.72, 1.60];

nombres = { ...
    '1. PID lineal', ...
    '2. PID no lineal (Lyapunov)', ...
    '3. PD + gravedad', ...
    '4. PD+ (Slotine-Li)', ...
    '5. Par calculado (CTC)', ...
    '6. PID difuso Mamdani', ...
    '7. Cinemático CLIK-DLS', ...
    '8. CTC + neuro-precomp', ...
    '9. LQR dinámico integral', ...
    '10. CTC-PID NSGA-II robusto'};

% Cargar ganancias óptimas NSGA-II desde datos_matlab si existen
nsga_file = fullfile('..', 'data', 'datos_matlab', 'ganancias_nsga2.csv');
if isfile(nsga_file)
    g_nsga = readmatrix(nsga_file);
else
    g_nsga = [1150 1280 1220 1800 2200 2100 72 82 78];
end

p_carga = p; p_carga.m3 = p.m3 + 0.150;
fprintf('\n=== COMPARACION 10 CONTROLADORES EN MATLAB (Carga 150 g, T=1.95s, dt=5ms) ===\n');
fprintf('%-30s | %8s | %10s | %9s | %s\n', 'Controlador', 'RMS[deg]', 'ErrFin[mm]', 'ThermRat', 'Cumple');
fprintf('%s\n', repmat('-', 1, 75));

figure('Name', 'Verificación 10 Controladores MATLAB (150 g)', 'Color', 'w');
hold on; grid on;
for id = 1:10
    res = simular_controlador(p, p_carga, id, wp, tt_wp, 1.95, 0.005, g_nsga);
    fprintf('%-30s | %8.3f | %10.2f | %9.2f | %s\n', ...
        nombres{id}, res.rms_deg, res.err_final_mm, res.thermal_ratio, string(res.cumple));
    plot(res.t, res.e_cart_mm, 'LineWidth', 1.3, 'DisplayName', nombres{id});
end
yline(5.0, '--r', 'Meta 5 mm', 'LineWidth', 1.2);
xlabel('Tiempo [s]'); ylabel('Error cartesiano [mm]');
title('Seguimiento de 10 Controladores en MATLAB (Planta con 150 g)');
legend('Location', 'northeastoutside');

%% 4. Verificación cruzada DH vs Python (si existe trayectoria_python.csv)
py_csv = fullfile('..', 'data', 'datos_matlab', 'verificacion_trayectoria_python.csv');
if isfile(py_csv)
    D = readmatrix(py_csv); % columnas: t, q1..3, p_x..z, tau1..3 (CTC-NSGA2 nominal)
    res_nom = simular_controlador(p, p, 10, wp, tt_wp, D(end,1), D(2,1)-D(1,1), g_nsga);
    diff_q = max(abs(res_nom.q - D(:,2:4)), [], 'all');
    fprintf('\nConcordancia cruzada MATLAB vs Python (CTC-NSGA2 nominal): max|dq| = %.3e rad\n', diff_q);
end

%% ================= FUNCIONES LOCALES =================
function M = DHL(theta, d, a, alpha)
    ct = cos(theta); st = sin(theta); ca = cos(alpha); sa = sin(alpha);
    M = [ct, -st*ca,  st*sa, a*ct;
         st,  ct*ca, -ct*sa, a*st;
          0,     sa,     ca,    d;
          0,      0,      0,    1];
end

function pos = cinematica_directa(p, q)
    T03 = DHL(q(1), p.d1, 0, pi/2) * DHL(q(2), 0, p.l1, 0) * DHL(q(3), 0, p.l2, 0);
    pos = T03(1:3, 4);
end

function q = cinematica_inversa(p, xyz, elbow)
    rho = hypot(xyz(1), xyz(2));
    zz  = xyz(3) - p.d1;
    D = max(-1, min(1, (rho^2 + zz^2 - p.l1^2 - p.l2^2)/(2*p.l1*p.l2)));
    q3 = atan2(sign(elbow)*sqrt(max(0, 1 - D^2)), D);
    q2 = atan2(zz, rho) - atan2(p.l2*sin(q3), p.l1 + p.l2*cos(q3));
    q1 = atan2(xyz(2), xyz(1));
    q = [q1; q2; q3];
end

function J = jacobiano(p, q)
    r = p.l1*cos(q(2)) + p.l2*cos(q(2)+q(3));
    dr2 = -p.l1*sin(q(2)) - p.l2*sin(q(2)+q(3));
    dr3 = -p.l2*sin(q(2)+q(3));
    J = [-r*sin(q(1)), dr2*cos(q(1)), dr3*cos(q(1));
          r*cos(q(1)), dr2*sin(q(1)), dr3*sin(q(1));
          0,           r,             p.l2*cos(q(2)+q(3))];
end

function M = matriz_inercia(p, q)
    c2 = cos(q(2)); c3 = cos(q(3)); c23 = cos(q(2)+q(3));
    r3 = p.l1*c2 + p.l2*c23;
    m11 = p.I1 + p.m2*p.l1^2*c2^2 + p.m3*r3^2;
    m22 = p.m2*p.l1^2 + p.m3*(p.l1^2 + p.l2^2 + 2*p.l1*p.l2*c3);
    m23 = p.m3*(p.l2^2 + p.l1*p.l2*c3);
    m33 = p.m3*p.l2^2;
    M = [m11, 0, 0; 0, m22, m23; 0, m23, m33];
end

function C = matriz_coriolis(p, q, dq)
    c2 = cos(q(2)); s2 = sin(q(2)); s3 = sin(q(3)); c23 = cos(q(2)+q(3)); s23 = sin(q(2)+q(3));
    r3 = p.l1*c2 + p.l2*c23;
    dm11_2 = -2*p.m2*p.l1^2*c2*s2 - 2*p.m3*r3*(p.l1*s2 + p.l2*s23);
    dm11_3 = -2*p.m3*r3*(p.l2*s23);
    h = -p.m3*p.l1*p.l2*s3;
    C = [0.5*(dm11_2*dq(2) + dm11_3*dq(3)), 0.5*dm11_2*dq(1), 0.5*dm11_3*dq(1);
        -0.5*dm11_2*dq(1),                  h*dq(3),          h*(dq(2)+dq(3));
        -0.5*dm11_3*dq(1),                 -h*dq(2),          0];
end

function gv = vector_gravedad(p, q)
    c2 = cos(q(2)); c23 = cos(q(2)+q(3));
    gv = [0; (p.m2 + p.m3)*p.l1*p.g*c2 + p.m3*p.l2*p.g*c23; p.m3*p.l2*p.g*c23];
end

function [qd, dqd, ddqd] = eval_quintica(wp, tt, t)
    if t <= tt(1), qd = wp(:,1); dqd = zeros(3,1); ddqd = zeros(3,1); return; end
    if t >= tt(end), qd = wp(:,end); dqd = zeros(3,1); ddqd = zeros(3,1); return; end
    for k = 1:length(tt)-1
        if t >= tt(k) && t < tt(k+1)
            T = tt(k+1) - tt(k); s = (t - tt(k))/T; dq = wp(:,k+1) - wp(:,k);
            qd   = wp(:,k) + (10*s^3 - 15*s^4 + 6*s^5)*dq;
            dqd  = ((30*s^2 - 60*s^3 + 30*s^4)/T)*dq;
            ddqd = ((60*s - 180*s^2 + 120*s^3)/T^2)*dq;
            return;
        end
    end
end

function res = simular_controlador(p_nom, p_pl, id, wp, tt_wp, T_tot, dt, g_nsga)
    N = round(T_tot / dt); h = dt / 5;
    q = wp(:,1); dq = zeros(3,1); e_int = zeros(3,1);
    W_rbf = zeros(3, 9); centers = linspace(-1.5, 1.5, 9);
    t_arr = zeros(N+1, 1); q_arr = zeros(N+1, 3); qd_arr = zeros(N+1, 3);
    tau_arr = zeros(N+1, 3); e_cart_mm = zeros(N+1, 1);

    for k = 1:N+1
        t = (k-1)*dt;
        [qd, dqd, ddqd] = eval_quintica(wp, tt_wp, t);
        e = qd - q; ed = dqd - dq;
        M = matriz_inercia(p_nom, q); C = matriz_coriolis(p_nom, q, dq);
        gv = vector_gravedad(p_nom, q); fv = p_nom.Fv .* dq;

        switch id
            case 1 % PID lineal
                e_int = max(-0.35, min(0.35, e_int + e*dt));
                u = [12;14;12].*e + [4;6;5].*e_int + [0.45;0.55;0.45].*ed;
            case 2 % PID no lineal certificado Lyapunov
                e_int = max(-0.35, min(0.35, e_int + (tanh(4*e)/4)*dt));
                u = 22.0*e + 1.8*e_int + 0.28*ed + gv;
            case 3 % PD + gravedad
                u = [16;18;14].*e + [0.45;0.55;0.42].*ed + gv;
            case 4 % PD+ Slotine-Li
                u = M*ddqd + C*dqd + gv + p_nom.Fv.*dqd + [16;18;14].*e + [0.50;0.60;0.45].*ed;
            case 5 % Par calculado clásico
                u = M*(ddqd + 484*e + 46.2*ed) + C*dq + gv + fv;
            case 6 % PID difuso Mamdani
                e_int = max(-0.30, min(0.30, e_int + e*dt));
                en = min(1, abs(e)/0.35); edn = min(1, abs(ed)/1.5);
                kp_s = 1.0 + 0.75*en + 0.25*edn; kv_s = 0.9 + 0.2*en + 0.7*edn;
                u = ([12;15;12].*kp_s).*e + [5;7;6].*e_int + ([0.40;0.50;0.40].*kv_s).*ed + gv;
            case 7 % CLIK-DLS
                ec = cinematica_directa(p_nom, qd) - cinematica_directa(p_nom, q);
                J = jacobiano(p_nom, q);
                Jp = J' / (J*J' + 0.025^2 * eye(3));
                dq_cmd = dqd + Jp*(10.0*ec);
                u = M*(ddqd + 40*(dq_cmd - dq) + 320*e) + C*dq + gv + fv;
            case 8 % CTC + Neuro-Precomp RBF
                s = ed + 10*e; tau_nn = zeros(3,1);
                for j = 1:3
                    phi = exp(-((q(j)+0.3*dq(j) - centers).^2)/(2*0.65^2))';
                    tau_nn(j) = W_rbf(j,:)*phi;
                    W_rbf(j,:) = max(-0.8, min(0.8, W_rbf(j,:) + 2.8*(s(j)*phi' - 0.05*abs(s(j))*W_rbf(j,:))*dt));
                end
                u = M*(ddqd + 484*e + 46.2*ed) + C*dq + gv + p_nom.Fv.*dqd + tau_nn;
            case 9 % LQR dinámico integral
                e_int = max(-0.45, min(0.45, e_int + e*dt));
                u = M*(ddqd + 950*e + 1549*e_int + 62*ed) + C*dq + gv + p_nom.Fv.*dqd;
            case 10 % CTC-PID NSGA-II robusto
                e_int = max(-0.50, min(0.50, e_int + e*dt));
                Kp = g_nsga(1:3)'; Ki = g_nsga(4:6)'; Kv = g_nsga(7:9)';
                u = M*(ddqd + Kp.*e + Ki.*e_int + Kv.*ed) + C*dq + gv + p_nom.Fv.*dqd;
        end
        u = max(-p_pl.tau_max, min(p_pl.tau_max, u));
        t_arr(k) = t; q_arr(k,:) = q'; qd_arr(k,:) = qd'; tau_arr(k,:) = u';
        e_cart_mm(k) = norm(cinematica_directa(p_pl, qd) - cinematica_directa(p_pl, q))*1000;
        if k == N+1, break; end

        for sub = 1:5
            f = @(x) [x(4:6); matriz_inercia(p_pl, x(1:3)) \ (u - matriz_coriolis(p_pl, x(1:3), x(4:6))*x(4:6) - vector_gravedad(p_pl, x(1:3)) - p_pl.Fv.*x(4:6))];
            xx = [q; dq];
            k1 = f(xx); k2 = f(xx + 0.5*h*k1); k3 = f(xx + 0.5*h*k2); k4 = f(xx + h*k3);
            xx = xx + (h/6)*(k1 + 2*k2 + 2*k3 + k4);
            q = xx(1:3); dq = xx(4:6);
        end
    end
    res.t = t_arr; res.q = q_arr; res.e_cart_mm = e_cart_mm;
    res.rms_deg = rad2deg(sqrt(mean((qd_arr - q_arr).^2, 'all')));
    res.err_final_mm = e_cart_mm(end);
    res.thermal_ratio = max(sqrt(mean(tau_arr.^2, 1))' ./ p_pl.tau_cont);
    res.cumple = (res.err_final_mm <= 5.0);
end
