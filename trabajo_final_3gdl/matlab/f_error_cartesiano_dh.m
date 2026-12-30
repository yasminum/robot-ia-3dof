function e_mm = f_error_cartesiano_dh(u)
% F_ERROR_CARTESIANO_DH  Error cartesiano 3D [mm] vía Denavit-Hartenberg (DHL)
%   Entrada u (6x1): [qd(3); q(3)]
%   Salida  e_mm (1x1): ||p_DH(qd) - p_DH(q)|| * 1000 [mm]

    cfg = evalin('base', 'SIM_CFG');
    p   = cfg.p_nom;

    qd = u(1:3);
    q  = u(4:6);

    pd = fk_dhl(p, qd);
    pa = fk_dhl(p, q);
    e_mm = norm(pd - pa) * 1000.0;
end

function pos = fk_dhl(p, q)
    T03 = DHL_local(q(1), p.d1, 0, 90) * DHL_local(q(2), 0, p.l1, 0) * DHL_local(q(3), 0, p.l2, 0);
    pos = T03(1:3, 4);
end

function M = DHL_local(theta, d, a, alpha_deg)
    ct = cos(theta); st = sin(theta);
    ca = cosd(alpha_deg); sa = sind(alpha_deg);
    M = [ct, -st*ca,  st*sa, a*ct; ...
         st,  ct*ca, -ct*sa, a*st; ...
          0,     sa,     ca,    d; ...
          0,      0,      0,    1];
end
