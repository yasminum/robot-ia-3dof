%% Ejecutar_6_Casos_Caras_Equipo.m
% Evalúa los 6 puntos de vista de la Sesión 13 (3 activaciones x Bias No/Sí)
% sobre el dataset balanceado del Grupo 2 (10 fotos/persona) con todas las
% prácticas anti-sobreajuste (Batch, L2, Early Stopping y Validación no vista).

clear; clc; close all;

data_dir = fullfile('..', 'data', 'datos_matlab');
Xtr_raw = readmatrix(fullfile(data_dir, 'Z_train_pca24.csv'));
Ytr     = readmatrix(fullfile(data_dir, 'Y_train_aug.csv'));
Xva_raw = readmatrix(fullfile(data_dir, 'Z_val_pca24.csv'));
Yva     = readmatrix(fullfile(data_dir, 'Y_val_orig.csv'));

acts = {'sigmoidea1', 'sigmoidea2', 'gaussiana'};
biases = [0, 1];
nm = 12; lambda = 0.005; max_iter = 2500; epsab = 1e-6; paciencia = 200;

fprintf('=== 6 CASOS DE ACTIVACION Y BIAS (DATASET BALANCEADO 5x10=50) ===\n');
fprintf('%-12s | %-4s | %6s | %8s | %8s | %8s\n', 'Activacion', 'Bias', 'Iter', 'AccTrain', 'AccVal', 'J_val');
fprintf('%s\n', repmat('-', 1, 62));

figure('Name', '6 Casos Activación x Bias (Validación No Vista)', 'Color', 'w');
idx_plot = 0;

for a_i = 1:length(acts)
    for b_i = 1:length(biases)
        idx_plot = idx_plot + 1;
        act = acts{a_i}; bias = biases(b_i);
        eta = 0.08; if strcmp(act, 'gaussiana'), eta = 0.05; end

        Xtr = Xtr_raw; Xva = Xva_raw;
        if bias == 1
            Xtr = [Xtr, ones(size(Xtr,1),1)];
            Xva = [Xva, ones(size(Xva,1),1)];
        end
        [nx, ne] = size(Xtr); ns = size(Ytr, 2);
        rng(42);
        v = (2*rand(ne, nm) - 1) * sqrt(1/ne);
        w = (2*rand(nm, ns) - 1) * sqrt(1/nm);

        Jold = inf; best_Jv = inf; best_v = v; best_w = w; wait_es = 0;
        Jtr_h = []; Jva_h = [];
        for it = 1:max_iter
            m = Xtr * v;
            [n, dndm] = activar(m, act);
            out = n * w;
            er = out - Ytr;
            J = 0.5*sum(er(:).^2)/nx + 0.5*lambda*(sum(w(:).^2)+sum(v(:).^2));
            dJdw = (n' * er)/nx + lambda*w;
            dJdv = (Xtr' * ((er * w') .* dndm))/nx + lambda*v;
            w = w - eta*dJdw; v = v - eta*dJdv;

            [nv, ~] = activar(Xva * v, act);
            out_v = nv * w;
            Jv = 0.5*sum(sum((out_v - Yva).^2))/size(Xva,1);
            Jtr_h(it) = J; Jva_h(it) = Jv;

            if Jv < best_Jv - 1e-6
                best_Jv = Jv; best_v = v; best_w = w; wait_es = 0;
            else
                wait_es = wait_es + 1;
                if it > 80 && wait_es >= paciencia, v = best_v; w = best_w; break; end
            end
            if it > 50 && abs(J - Jold) < epsab, break; end
            Jold = J;
        end
        [nt, ~] = activar(Xtr*v, act); [~, pt] = max(nt*w, [], 2); [~, yt] = max(Ytr, [], 2);
        [nv, ~] = activar(Xva*v, act); [~, pv] = max(nv*w, [], 2); [~, yv] = max(Yva, [], 2);
        fprintf('%-12s | %-4s | %6d | %7.2f%% | %7.2f%% | %8.4f\n', ...
            act, string(bias==1), it, 100*mean(pt==yt), 100*mean(pv==yv), best_Jv);

        subplot(3, 2, idx_plot);
        plot(Jtr_h, 'b-', 'LineWidth', 1.2); hold on; plot(Jva_h, 'r--', 'LineWidth', 1.2); grid on;
        title(sprintf('%s | Bias=%d (Val=%.1f%%)', act, bias, 100*mean(pv==yv)));
        xlabel('Iter'); ylabel('J');
    end
end

function [n, dndm] = activar(m, act)
    mc = max(-30, min(30, m));
    switch act
        case 'sigmoidea1'
            n = 1 ./ (1 + exp(-mc)); dndm = n .* (1 - n);
        case 'sigmoidea2'
            n = 2 ./ (1 + exp(-mc)) - 1; dndm = 0.5 * (1 - n.*n);
        case 'gaussiana'
            mg = max(-8, min(8, m)); n = exp(-mg.^2); dndm = -2 * n .* mg;
    end
end
