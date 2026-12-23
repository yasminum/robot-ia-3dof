%% Neuroncarasvalida_Equipo10.m
% Basado directamente en Neuroncarasvalida.m del profesor (Sesión 14).
% Evalúa el modelo entrenado exclusivamente sobre las 15 fotos de VALIDACIÓN NO VISTAS
% (3 fotos por cada uno de los 5 integrantes: Amit, Franklin, Jose_Luis, Raquel, Yasmin).

clear; clc; close all;

clases = {'Amit', 'Franklin', 'Jose_Luis', 'Raquel', 'Yasmin'};
data_dir = fullfile('..', 'data', 'datos_matlab');
x_va  = readmatrix(fullfile(data_dir, 'Z_val_pca24.csv'));
yb_va = readmatrix(fullfile(data_dir, 'Y_val_orig.csv'));
nx = size(x_va, 1);

if isfile('pesoscaras_equipo.mat')
    load('pesoscaras_equipo.mat', 'v', 'w', 'bias');
else
    % Carga directa de los pesos unificados del informe PDF si no se corrió entrenamiento local
    v = readmatrix(fullfile(data_dir, 'pesos_v_unificado.csv'));
    w = readmatrix(fullfile(data_dir, 'pesos_w_unificado.csv'));
    bias = 1;
end

if bias == 1
    x_va = [x_va, ones(nx, 1)];
end

umbral = 0.60;
aciertos = 0;
conf_mat = zeros(5, 5);

fprintf('=== VALIDACION EN 15 FOTOS NO VISTAS (Umbral = %.2f) ===\n', umbral);
for k = 1:nx
    in = x_va(k, :)';
    m = v' * in;
    n = 2.0 ./ (1 + exp(-max(-30, min(30, m)))) - 1;  % Sigmoidea Tipo 2
    out = w' * n;
    z = 4.5 * (out - max(out));
    probs = exp(z) / sum(exp(z));
    [conf, pred] = max(probs);
    [~, real_cls] = max(yb_va(k, :));
    conf_mat(real_cls, pred) = conf_mat(real_cls, pred) + 1;
    ok = (pred == real_cls);
    aciertos = aciertos + ok;
    estado = 'AUTORIZADO'; if conf < umbral, estado = 'RECHAZADO'; end
    fprintf('Muestra %2d | Real: %-10s | Pred: %-10s (conf=%.2f, %s) | %s\n', ...
        k, clases{real_cls}, clases{pred}, conf, estado, string(ok));
end

fprintf('\nExactitud en validación NO VISTA: %.2f%% (%d / %d)\n', 100*aciertos/nx, aciertos, nx);
disp('Matriz de confusión (filas=real, cols=pred):');
disp(array2table(conf_mat, 'RowNames', clases, 'VariableNames', clases));
