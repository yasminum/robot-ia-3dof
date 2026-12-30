function xyz_mm = f_cinematica_directa_dh(u)
% F_CINEMATICA_DIRECTA_DH  Bloque MATLAB Function de Cinemática Directa (DHL)
%   Recibe las 3 salidas articulares [theta1; theta2; theta3] [rad] desde la planta
%   y calcula las coordenadas cartesianas [x; y; z] [mm] del efector final para
%   visualizar directamente en Simulink el recorrido Punto A (Home) -> B (Pick) -> C (Place).
%
%   Entrada u (3x1): [q1; q2; q3] en radianes
%   Salida xyz_mm (3x1): [x; y; z] en milímetros

    cfg = evalin('base', 'SIM_CFG');
    p   = cfg.p_nom;

    q1 = u(1);
    q2 = u(2);
    q3 = u(3);

    T03 = DHL_local(q1, p.d1, 0, 90) * ...
          DHL_local(q2, 0, p.l1, 0)  * ...
          DHL_local(q3, 0, p.l2, 0);

    xyz_mm = T03(1:3, 4) * 1000.0;
end

function M = DHL_local(theta, d, a, alpha_deg)
    ct = cos(theta); st = sin(theta);
    ca = cosd(alpha_deg); sa = sind(alpha_deg);
    M = [ct, -st*ca,  st*sa, a*ct; ...
         st,  ct*ca, -ct*sa, a*st; ...
          0,     sa,     ca,    d; ...
          0,      0,      0,    1];
end
