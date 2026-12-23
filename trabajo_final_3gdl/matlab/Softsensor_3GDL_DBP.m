%% Softsensor_3GDL_DBP.m
% Implementación fiel a Softsensor2.m (Sesión 14: Dynamic Backpropagation / Red Dinámica)
% para estimar la velocidad articular q̇₂(k) del brazo 3 GDL sin tacómetro.
% Entrenamiento: trayectoria nominal; Validación: trayectoria NO VISTA con carga 150 g.

clear; clc; close all;

data_dir = fullfile('..', 'data', 'datos_matlab');
Dtr = readmatrix(fullfile(data_dir, 'softsensor_train.csv'));    % [t, q2, tau2, dq2]
Dva = readmatrix(fullfile(data_dir, 'softsensor_val_150g.csv')); % [t, q2, tau2, dq2]

dq_inc_tr = [0; diff(Dtr(:,2))];
dq_inc_va = [0; diff(Dva(:,2))];

kq = max(abs(Dtr(:,2))); kdq = max(abs(dq_inc_tr));
kt = max(abs(Dtr(:,3))); kv  = max(abs(Dtr(:,4)));

q_n = Dtr(:,2)/kq; dqi_n = dq_inc_tr/kdq; t_n = Dtr(:,3)/kt; y_des = Dtr(:,4)/kv;
ndata = length(y_des);

ne = 5; nm = 12; ns = 1;
rng(42);
v = 0.15*randn(ne, nm); w = 0.15*randn(nm, ns);
c = zeros(nm, 1); a = ones(nm, 1);

eta = 0.30; etac = 0.08; etaa = 0.08;
outsum2 = sum(y_des(2:end).^2);
hist_err = [];

for ep = 1:250
    dy1dw_t = zeros(nm, 1); dy1dv_t = zeros(ne, nm);
    dy1dc_t = zeros(nm, 1); dy1da_t = zeros(nm, 1);
    dJdw_t = zeros(nm, 1);  dJdv_t = zeros(ne, nm);
    dJdc_t = zeros(nm, 1);  dJda_t = zeros(nm, 1);
    x = y_des(1); ersum2 = 0; a_s = max(a, 0.2);

    for k = 1:ndata-1
        in_red = [x; dqi_n(k+1); q_n(k); t_n(k); 1.0];
        m = v' * in_red;
        n = 2.0 ./ (1 + exp(-max(-20, min(20, (m - c) ./ a_s)))) - 1;
        out_red = w' * n;
        dndm = (1 - n.*n) ./ (2 * a_s);

        dy1dw_s = n;
        dy1dv_s = in_red * (w .* dndm)';
        dy1dc_s = w .* ((n.*n - 1) ./ (2 * a_s));
        dy1da_s = w .* ((n.*n - 1) .* (m - c) ./ (2 * a_s.^2));

        jacob = max(-0.88, min(0.88, (w .* dndm)' * v(1, :)'));
        dy1dw_t = dy1dw_s + jacob * dy1dw_t;
        dy1dv_t = dy1dv_s + jacob * dy1dv_t;
        dy1dc_t = dy1dc_s + jacob * dy1dc_t;
        dy1da_t = dy1da_s + jacob * dy1da_t;

        er = out_red - y_des(k+1);
        dJdw_t = dJdw_t + er * dy1dw_t;
        dJdv_t = dJdv_t + er * dy1dv_t;
        dJdc_t = dJdc_t + er * dy1dc_t;
        dJda_t = dJda_t + er * dy1da_t;
        ersum2 = ersum2 + er^2;
        x = max(-2.5, min(2.5, out_red));
    end
    w = w - eta  * max(-1, min(1, dJdw_t / ndata));
    v = v - eta  * max(-1, min(1, dJdv_t / ndata));
    c = c - etac * max(-1, min(1, dJdc_t / ndata));
    a = max(0.25, min(4.0, a - etaa * max(-1, min(1, dJda_t / ndata))));
    hist_err(ep) = 100 * sqrt(ersum2 / outsum2);
    if hist_err(ep) <= 2.5, break; end
end

% Validación recurrente en trayectoria NO VISTA con carga 150 g
qv_n = Dva(:,2)/kq; dqiv_n = dq_inc_va/kdq; tv_n = Dva(:,3)/kt;
yhat_va = zeros(size(Dva,1), 1); x = Dva(1,4)/kv; yhat_va(1) = x;
for k = 1:size(Dva,1)-1
    in_red = [x; dqiv_n(k+1); qv_n(k); tv_n(k); 1.0];
    n = 2.0 ./ (1 + exp(-max(-20, min(20, (v'*in_red - c) ./ max(a, 0.2))))) - 1;
    x = max(-2.5, min(2.5, w' * n));
    yhat_va(k+1) = x;
end
yhat_va = yhat_va * kv;
err_val_pct = 100 * norm(yhat_va - Dva(:,4)) / norm(Dva(:,4));
fprintf('Soft Sensor DBP | ErrRel Train: %.2f%% | ErrRel Val (150g no vista): %.2f%%\n', hist_err(end), err_val_pct);

figure('Name', 'Soft Sensor DBP (Sesión 14)', 'Color', 'w');
subplot(2,1,1); plot(hist_err, 'LineWidth', 1.4); grid on; ylabel('Error Rel [%]'); title('Convergencia DBP');
subplot(2,1,2); plot(Dva(:,1), Dva(:,4), 'r-', 'LineWidth', 1.5); hold on;
plot(Dva(:,1), yhat_va, 'b--', 'LineWidth', 1.4); grid on;
xlabel('Tiempo [s]'); ylabel('q̇₂ [rad/s]'); legend('Real (150 g)', 'Soft Sensor DBP');
