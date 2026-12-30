%% ========================================================================
%  Modelo_Dinamico_Simbolico_DH_Lyapunov.m
%  Derivación simbólica del modelo dinámico 3 GDL mediante Denavit-Hartenberg
%  (función DHL de clase, Sesión 10) y Euler-Lagrange, con certificación
%  formal de estabilidad de Lyapunov (Kelly-Santibáñez) para 0 g, 50 g y 150 g
%  sin depender de la fricción viscosa Fv.
%  Grupo 2 — Maestría en Inteligencia Artificial (UNI)
%% ========================================================================
clc
clear

syms theta1(t) theta2(t) theta3(t)
syms d1 l1 l2
syms m1 m2 m3 g
syms I1 I2 I3

%%% Vector de gravedad %%%
gr = [ 0
       0
      -g];

%%% Matrices Denavit-Hartenberg (Tabla DH del brazo antropomórfico 3 GDL) %%%
M01 = DHL(theta1(t), d1, 0,  90);
M12 = DHL(theta2(t),  0, l1,  0);
M23 = DHL(theta3(t),  0, l2,  0);

M02 = simplify(M01*M12)
M03 = simplify(M01*M12*M23)

%%% Eslabón 1 (Base rotacional sobre eje Z) %%%
rcm1 = M01(1:3, 4);
vcm1 = diff(rcm1, t);

w1 = [0
      0
      diff(theta1(t), t)];

cI1 = [0 0 0
       0 0 0
       0 0 I1];

Ec1 = simplify(0.5*m1*(vcm1.')*vcm1 + 0.5*(w1.')*cI1*w1);
Ep1 = simplify(-m1*(gr.')*rcm1);

%%% Eslabón 2 (Hombro-Codo, masa concentrada en codo a distancia l1) %%%
rcm2 = M02(1:3, 4);
vcm2 = diff(rcm2, t);

w2 = [0
      0
      diff(theta2(t), t)];

cI2 = [0 0 0
       0 0 0
       0 0 I2];

Ec2 = simplify(0.5*m2*(vcm2.')*vcm2 + 0.5*(w2.')*cI2*w2);
Ep2 = simplify(-m2*(gr.')*rcm2);

%%% Eslabón 3 (Codo-Efector, masa concentrada en punta a distancia l2) %%%
rcm3 = M03(1:3, 4);
vcm3 = diff(rcm3, t);

w3 = [0
      0
      diff(theta2(t), t) + diff(theta3(t), t)];

cI3 = [0 0 0
       0 0 0
       0 0 I3];

Ec3 = simplify(0.5*m3*(vcm3.')*vcm3 + 0.5*(w3.')*cI3*w3);
Ep3 = simplify(-m3*(gr.')*rcm3);

%%% Lagrangiano y Ecuaciones de Euler-Lagrange %%%
Ec = simplify(Ec1 + Ec2 + Ec3);
Ep = simplify(Ep1 + Ep2 + Ep3);
L  = simplify(Ec - Ep);

theta   = [theta1(t) theta2(t) theta3(t)];
theta_p = diff(theta, t);

N = length(theta);
for i = 1 : N
    tao(i, 1) = simplify(diff(diff(L, theta_p(1, i)), t) - diff(L, theta(1, i)));
end
tao

%%% Vector de Gravedad g(q) %%%
for i = 1 : 3
    g_vec(i, 1) = diff(Ep, theta(1, i));
end
g_vec = simplify(g_vec)

%%% Matriz Jacobiana de Gravedad Kgg = dg(q)/dq (3 GDL) %%%
theta_col = [theta1(t)
             theta2(t)
             theta3(t)];
m = length(theta_col);
for i = 1 : m
    for j = 1 : m
        Kgg(i, j) = simplify(diff(g_vec(i, 1), theta_col(j, 1)));
    end
end
Kgg

%%% Configuración crítica (theta2 = pi/2, theta3 = 0) para cota Kg %%%
Kg_g = subs(Kgg, [theta1(t) theta2(t) theta3(t)], [0 pi/2 0])

%%% Parámetros físicos del brazo 3 GDL (Conejo Benítez, 2021) %%%
d1_n = 0.079;
l1_n = 0.113;
l2_n = 0.140;
m1_n = 0.147;
m2_n = 0.116;
m3_0 = 0.080;
I1_n = 2.0e-4;
I2_n = 0.0;
I3_n = 0.0;
g_n  = 9.81;

%%% Certificación formal de Lyapunov (0 g, 50 g y 150 g) SIN depender de Fv %%%
% 1) PID No Lineal Lyapunov (Sesión 10): Kp = 22.0, Ki = 1.8, Kv = 0.28
% 2) Envolvente PID Difuso Mamdani-Lyapunov (Sesión 14): Kp >= 22.0, Ki <= 2.4, Kv >= 0.28
Kp_cert = 22.0;
Kv_cert = 0.28;
t_grid  = linspace(-pi, pi, 65);

fprintf('\n=== CERTIFICACION FORMAL DE LYAPUNOV (SIN Fv, n = 3 GDL) ===\n');
for Ki_cert = [1.8, 2.4]
    if Ki_cert == 1.8
        fprintf('\n-- Caso A: PID No Lineal Fijo (Kp=%.1f, Ki=%.1f, Kv=%.2f) --\n', Kp_cert, Ki_cert, Kv_cert);
    else
        fprintf('\n-- Caso B: Envolvente Peor Caso PID Difuso Mamdani (Kp_min=%.1f, Ki_max=%.1f, Kv_min=%.2f) --\n', Kp_cert, Ki_cert, Kv_cert);
    end
    for carga_kg = [0.0, 0.050, 0.150]
        m3_tot = m3_0 + carga_kg;
        % Cota Kg multiplicada por n = 3 grados de libertad
        Kg = 3 * ((m2_n + m3_tot)*l1_n + m3_tot*l2_n) * g_n;

        Mi = inf;
        Ma = -inf;
        for ii = 1 : length(t_grid)
            c2 = cos(t_grid(ii));
            for jj = 1 : length(t_grid)
                c3  = cos(t_grid(jj));
                c23 = cos(t_grid(ii) + t_grid(jj));
                r3  = l1_n*c2 + l2_n*c23;

                M11 = I1_n + (m2_n*l1_n^2 + I2_n)*c2^2 + m3_tot*r3^2 + I3_n*c23^2;
                M22 = m2_n*l1_n^2 + I2_n + m3_tot*(l1_n^2 + l2_n^2 + 2*l1_n*l2_n*c3) + I3_n;
                M23 = m3_tot*(l2_n^2 + l1_n*l2_n*c3) + I3_n;
                M33 = m3_tot*l2_n^2 + I3_n;

                M_num = [M11  0    0
                         0    M22  M23
                         0    M23  M33];
                ev = eig(M_num);
                Mi = min(Mi, min(ev));
                Ma = max(Ma, max(ev));
            end
        end
        Kv_min = (Ma^2 * Ki_cert) / ((Kp_cert - Kg) * Mi);
        cumple = (Kp_cert > Kg) && (Kv_cert > Kv_min);
        fprintf('Carga %3d g | Kg=%.4f < Kp=%.1f | M_min=%.6f | M_max=%.6f | Kv_min=%.4f < Kv=%.2f (margen %.2fx) | CUMPLE: %s\n', ...
            round(carga_kg*1000), Kg, Kp_cert, Mi, Ma, Kv_min, Kv_cert, Kv_cert/Kv_min, string(cumple));
    end
end

%%% Función Denavit-Hartenberg (DHL) en grados para alpha (sin toolboxes extra) %%%
function M = DHL(theta, d, a, alpha_deg)
    Mrot_z = [cos(theta) -sin(theta) 0 0
              sin(theta)  cos(theta) 0 0
              0           0          1 0
              0           0          0 1];

    transl = [1 0 0 a
              0 1 0 0
              0 0 1 d
              0 0 0 1];

    ca = cosd(alpha_deg);
    sa = sind(alpha_deg);
    Mrot_x = [1  0   0  0
              0  ca -sa 0
              0  sa  ca 0
              0  0   0  1];

    M = Mrot_z * transl * Mrot_x;
end
