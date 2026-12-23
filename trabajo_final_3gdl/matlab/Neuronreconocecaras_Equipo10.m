%% Neuronreconocecaras_Equipo10.m
% Basado directamente en Neuronreconocecaras.m del profesor (Sesión 14),
% entrenado sobre el dataset BALANCEADO del Grupo 2 (10 fotos/integrante, 50 totales)
% e incorporando las 7 PRÁCTICAS ANTI-SOBREAJUSTE indicadas en clase:
%   1) Criterio de parada por convergencia (|J - Jold| < epsab) + Early Stopping en validación
%   2) Entrenamiento Batch promediando gradientes (dJdw/nx, dJdv/nx)
%   3) Separación estricta Train (7/clase) vs Validación NO VISTA (3/clase)
%   4) Normalización idéntica [-1, 1] y salidas One-Hot (5 clases)
%   5) Reducción de complejidad (PCA-24 ajustado solo en train, nm = 12)
%   6) Neurona Bias activada (bias = 1) + Sigmoidea Tipo 2 centrada en cero
%   7) Tasa moderada (eta = 0.08) + Regularización L2 (lambda = 0.01)

clear; clc; close all;

data_dir = fullfile('..', 'data', 'datos_matlab');
x_tr  = readmatrix(fullfile(data_dir, 'Z_train_pca24.csv'));
yb_tr = readmatrix(fullfile(data_dir, 'Y_train_aug.csv'));
x_va  = readmatrix(fullfile(data_dir, 'Z_val_pca24.csv'));
yb_va = readmatrix(fullfile(data_dir, 'Y_val_orig.csv'));

[nx, ne] = size(x_tr);
[~, ns]  = size(yb_tr);
nx_val   = size(x_va, 1);

nm = 12;          % Complejidad controlada (evita memorizar ruido)
bias = 1;         % Neurona bias activada
eta = 0.08;       % Tasa de aprendizaje moderada
lambda = 0.005;   % Regularización L2
epsab = 1e-6;     % Criterio de convergencia |J - Jold| < epsab
paciencia = 200;  % Early stopping en validación no vista
max_iter = 2500;

if bias == 1
    ne = ne + 1;
    x_tr = [x_tr, ones(nx, 1)];
    x_va = [x_va, ones(nx_val, 1)];
end

rng(42);
v = (2*rand(ne, nm) - 1) * sqrt(1/ne);
w = (2*rand(nm, ns) - 1) * sqrt(1/nm);

Jold = inf; best_Jval = inf; wait_es = 0;
best_v = v; best_w = w;
J_tr_hist = []; J_va_hist = [];

for iter = 1:max_iter
    % --- Entrenamiento Batch (acumulación de gradientes y actualización única /nx) ---
    dJdw = zeros(nm, ns);
    dJdv = zeros(ne, nm);
    err_tr_sq = 0;
    for k = 1:nx
        in = x_tr(k, :)';
        m = v' * in;
        n = 2.0 ./ (1 + exp(-max(-30, min(30, m)))) - 1;  % Sigmoidea Tipo 2
        out = w' * n;
        er = out - yb_tr(k, :)';
        dndm = 0.5 * (1 - n .* n);                        % Derivada Sigmoidea 2
        dJdw = dJdw + n * er';
        dJdv = dJdv + in * ((w * er) .* dndm)';
        err_tr_sq = err_tr_sq + 0.5 * sum(er.^2);
    end
    % Actualización Batch + Regularización L2
    w = w - eta * (dJdw / nx + lambda * w);
    v = v - eta * (dJdv / nx + lambda * v);

    JJ = err_tr_sq / nx + 0.5 * lambda * (sum(w(:).^2) + sum(v(:).^2));
    J_tr_hist(iter, 1) = JJ;

    % --- Evaluación en conjunto de VALIDACIÓN NO VISTO ---
    mv = v' * x_va';
    nv = 2.0 ./ (1 + exp(-max(-30, min(30, mv)))) - 1;
    out_v = (w' * nv)';
    J_val = 0.5 * sum(sum((out_v - yb_va).^2)) / nx_val;
    J_va_hist(iter, 1) = J_val;

    if J_val < best_Jval - 1e-6
        best_Jval = J_val; best_v = v; best_w = w; wait_es = 0;
    else
        wait_es = wait_es + 1;
        if iter > 80 && wait_es >= paciencia
            fprintf('Parada temprana (Early Stopping) en iteración %d (mejor J_val=%.5f)\n', iter, best_Jval);
            v = best_v; w = best_w;
            break;
        end
    end

    if iter > 50 && abs(JJ - Jold) < epsab
        fprintf('Convergencia alcanzada en iteración %d (|J - Jold| < %.1e)\n', iter, epsab);
        break;
    end
    Jold = JJ;
end

save('pesoscaras_equipo.mat', 'ne', 'ns', 'nm', 'v', 'w', 'bias', 'eta', 'lambda');

figure('Name', 'Curvas de Aprendizaje (Anti-Sobreajuste)', 'Color', 'w');
plot(J_tr_hist, 'b-', 'LineWidth', 1.5); hold on;
plot(J_va_hist, 'r--', 'LineWidth', 1.5); grid on;
xlabel('Iteración'); ylabel('Función de Costo J');
legend('Entrenamiento (Batch + L2)', 'Validación NO VISTA');
title('Convergencia con Criterio de Parada y Early Stopping');
