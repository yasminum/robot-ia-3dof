function ddq = f_planta_3gdl_simulink(u)
% F_PLANTA_3GDL_SIMULINK  Dinámica directa exacta Euler-Lagrange 3 GDL (Conejo Benítez, 2021)
%   Derivada con Denavit-Hartenberg (DHL) en Modelo_Dinamico_Simbolico_DH_Lyapunov.m.
%   Sin lazos algebraicos: resuelve M(q)*ddq = tau - C(q,dq)*dq - g(q) - Fv.*dq.
%   Entrada u (9x1): [tau(3); q(3); dq(3)]
%   Salida ddq (3x1): aceleraciones articulares [rad/s^2]

    cfg = evalin('base', 'SIM_CFG');
    p   = cfg.p_planta;

    tau = u(1:3);
    q   = u(4:6);
    dq  = u(7:9);

    c2  = cos(q(2)); s2  = sin(q(2));
    c3  = cos(q(3)); s3  = sin(q(3));
    c23 = cos(q(2) + q(3)); s23 = sin(q(2) + q(3));
    r3  = p.l1 * c2 + p.l2 * c23;

    % Matriz de inercia M(q) simétrica definida positiva
    m11 = p.I1 + p.m2 * p.l1^2 * c2^2 + p.m3 * r3^2;
    m22 = p.m2 * p.l1^2 + p.m3 * (p.l1^2 + p.l2^2 + 2 * p.l1 * p.l2 * c3);
    m23 = p.m3 * (p.l2^2 + p.l1 * p.l2 * c3);
    m33 = p.m3 * p.l2^2;
    M   = [m11, 0, 0; 0, m22, m23; 0, m23, m33];

    % Matriz de Coriolis y fuerzas centrífugas C(q, dq) (Mdot - 2C antisimétrica)
    dm11_2 = -2 * p.m2 * p.l1^2 * c2 * s2 - 2 * p.m3 * r3 * (p.l1 * s2 + p.l2 * s23);
    dm11_3 = -2 * p.m3 * r3 * (p.l2 * s23);
    h      = -p.m3 * p.l1 * p.l2 * s3;
    C = [ 0.5*(dm11_2*dq(2) + dm11_3*dq(3)), 0.5*dm11_2*dq(1), 0.5*dm11_3*dq(1); ...
         -0.5*dm11_2*dq(1),                  h*dq(3),          h*(dq(2) + dq(3)); ...
         -0.5*dm11_3*dq(1),                 -h*dq(2),          0 ];

    % Vector de gravedad g(q) y fricción viscosa Fv*dq
    gv  = [0; ...
           (p.m2 + p.m3) * p.l1 * p.g * c2 + p.m3 * p.l2 * p.g * c23; ...
           p.m3 * p.l2 * p.g * c23];
    fv  = p.Fv .* dq;

    ddq = M \ (tau - C * dq - gv - fv);
end
