function [clase_idx, clase_nombre, probs, c1, dp] = f_reconocer_rostro_mlp(z_pca24, v, w, clases)
% F_RECONOCER_ROSTRO_MLP  Inferencia del MLP facial 25(24+bias)-12-5 (Sesión 13-14)
%   Sigmoidea Tipo 2 centrada en cero + Softmax calibrado (beta = 4.5).
%   Entradas:
%     z_pca24 : vector fila o columna de 24 componentes PCA normalizadas
%     v       : pesos capa entrada->oculta (25 x 12)
%     w       : pesos capa oculta->salida  (12 x 5)
%     clases  : celda con nombres de las 5 clases
%   Salidas:
%     clase_idx    : índice ganador (1..5)
%     clase_nombre : nombre del integrante reconocido
%     probs        : vector 5x1 de probabilidades calibradas
%     c1           : confianza máxima (top-1) en [0, 1]
%     dp           : margen de separación (top-1 menos top-2) en [0, 1]

    in_vec = [z_pca24(:); 1.0];
    m = v' * in_vec;
    m_clip = max(-30.0, min(30.0, m));
    n = 2.0 ./ (1.0 + exp(-m_clip)) - 1.0;  % Sigmoidea Tipo 2
    out = w' * n;

    z = 4.5 * (out - max(out));
    z = max(-30.0, min(30.0, z));
    e_z = exp(z);
    probs = e_z / sum(e_z);

    [ps_ord, orden] = sort(probs, 'descend');
    clase_idx = orden(1);
    clase_nombre = clases{clase_idx};
    c1 = ps_ord(1);
    dp = ps_ord(1) - ps_ord(2);
end
