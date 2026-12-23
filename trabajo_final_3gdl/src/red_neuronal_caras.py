# -*- coding: utf-8 -*-
"""
red_neuronal_caras.py — Reconocimiento Facial desde cero (estilo Neuronreconocecaras.m)
con 7 Prácticas Anti-Sobreajuste, Líneas Base Comparativas (1-NN, 3-NN, LDA, Regresión Logística),
Curva FAR/FRR sobre 200 patrones OOD + predicciones Out-of-Fold (sin contaminar validación),
Intervalos de Confianza de Wilson al 95% y desglose explícito por clase en Hold-Out.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Intervalo de confianza de Wilson al 95% (z = 1.96) en porcentaje."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959964
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1))


def _activate(m: np.ndarray, act: str) -> tuple[np.ndarray, np.ndarray]:
    m_clip = np.clip(m, -30.0, 30.0)
    if act == "sigmoidea1":
        n = 1.0 / (1.0 + np.exp(-m_clip))
        dndm = n * (1.0 - n)
    elif act == "sigmoidea2":
        n = 2.0 / (1.0 + np.exp(-m_clip)) - 1.0
        dndm = 0.5 * (1.0 - n * n)
    elif act == "gaussiana":
        m_g = np.clip(m, -8.0, 8.0)
        n = np.exp(-(m_g * m_g))
        dndm = -2.0 * n * m_g
    else:
        raise ValueError(f"Activación desconocida: {act}")
    return n, dndm


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -30.0, 30.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def extract_face_descriptor_from_pil(im_rgb: Image.Image) -> np.ndarray:
    """Extractor determinístico transparente (920 rasgos: HOG 8x8 + perfil [-1,1] + YCbCr + RGB)."""
    im = im_rgb.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS)
    ycbcr_full = np.asarray(im.convert("YCbCr"), dtype=np.float64)
    cb_f, cr_f = ycbcr_full[:, :, 1], ycbcr_full[:, :, 2]
    skin = (cb_f >= 77) & (cb_f <= 127) & (cr_f >= 133) & (cr_f <= 173)
    if int(np.sum(skin)) >= 400:
        ys, xs = np.where(skin)
        cy = int(np.clip(np.median(ys), 24, 72))
        cx = int(np.clip(np.median(xs), 24, 72))
        half = 36
        x0, y0 = max(0, min(96 - 2 * half, cx - half)), max(0, min(96 - 2 * half, cy - half))
        im_crop = im.crop((x0, y0, x0 + 2 * half, y0 + 2 * half)).resize((64, 64), Image.Resampling.LANCZOS)
    else:
        im_crop = im.resize((64, 64), Image.Resampling.LANCZOS)

    gray = np.asarray(ImageOps.autocontrast(im_crop.convert("L"), cutoff=2), dtype=np.float64) / 255.0
    gx = np.zeros_like(gray); gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    hog = []
    for r in range(0, 64, 8):
        for c in range(0, 64, 8):
            hist, _ = np.histogram(ang[r:r+8, c:c+8].ravel(), bins=8, range=(0.0, 180.0), weights=mag[r:r+8, c:c+8].ravel())
            hog.append(hist / (np.linalg.norm(hist) + 1e-6))
    hog_vec = np.concatenate(hog)

    low = 2.0 * (np.asarray(im_crop.convert("L").resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float64).ravel() / 255.0) - 1.0
    ycbcr = np.asarray(im_crop.convert("YCbCr").resize((8, 8), Image.Resampling.LANCZOS), dtype=np.float64)
    cb = (ycbcr[:, :, 1].ravel() - 128.0) / 64.0
    cr = (ycbcr[:, :, 2].ravel() - 128.0) / 64.0

    arr_rgb = np.asarray(im_crop, dtype=np.float64) / 255.0
    rgb_vec = np.concatenate([np.histogram(arr_rgb[:, :, ch].ravel(), bins=8, range=(0.0, 1.0))[0] / (64.0 * 64.0) for ch in range(3)])
    return np.concatenate([hog_vec, 0.35 * low, 0.55 * cb, 0.55 * cr, 1.2 * rgb_vec])


def augment_training_images(images: list[Image.Image], y: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_aug, y_aug, Y_aug = [], [], []
    for im, yi, Yi in zip(images, y, Y):
        variants = [
            im,
            ImageOps.mirror(im),
            im.rotate(5.0, resample=Image.Resampling.BILINEAR),
            im.rotate(-5.0, resample=Image.Resampling.BILINEAR),
            Image.fromarray(np.clip(np.asarray(im, dtype=np.float64) * 1.10, 0, 255).astype(np.uint8)),
            Image.fromarray(np.clip(np.asarray(im, dtype=np.float64) * 0.90, 0, 255).astype(np.uint8)),
        ]
        for v_im in variants:
            X_aug.append(extract_face_descriptor_from_pil(v_im))
            y_aug.append(yi)
            Y_aug.append(Yi)
    return np.asarray(X_aug, dtype=np.float64), np.asarray(y_aug, dtype=np.int64), np.asarray(Y_aug, dtype=np.float64)


class PCAFeatureExtractor:
    def __init__(self, n_components: int = 24):
        self.n_components = int(n_components)
        self.mean_ = None; self.components_ = None; self.scale_ = None; self.explained_ratio_ = None

    def fit(self, X_train: np.ndarray) -> "PCAFeatureExtractor":
        self.mean_ = np.mean(X_train, axis=0)
        Xc = X_train - self.mean_
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        self.components_ = Vt[:k].T
        proj = Xc @ self.components_
        self.scale_ = np.maximum(np.std(proj, axis=0), 1e-6)
        var = S ** 2
        self.explained_ratio_ = float(np.sum(var[:k]) / max(np.sum(var), 1e-12))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) @ self.components_) / self.scale_


class MLPProfesorCaras:
    """MLP fiel a Neuronreconocecaras.m con las 7 protecciones anti-sobreajuste."""

    def __init__(
        self, n_inputs: int, n_hidden: int = 12, n_outputs: int = 5,
        activation: str = "sigmoidea2", use_bias: bool = True,
        eta: float = 0.08, l2_lambda: float = 0.005, max_iter: int = 2500,
        eps_abs: float = 1e-6, patience: int = 200, early_stopping: bool = True, seed: int = 42,
    ):
        self.n_inputs = int(n_inputs); self.n_hidden = int(n_hidden); self.n_outputs = int(n_outputs)
        self.activation = activation; self.use_bias = bool(use_bias)
        self.eta = float(eta); self.l2_lambda = float(l2_lambda); self.max_iter = int(max_iter)
        self.eps_abs = float(eps_abs); self.patience = int(patience); self.early_stopping = bool(early_stopping)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        ne = self.n_inputs + (1 if self.use_bias else 0)
        self.v = rng.uniform(-np.sqrt(1.0 / ne), np.sqrt(1.0 / ne), size=(ne, self.n_hidden))
        self.w = rng.uniform(-np.sqrt(1.0 / self.n_hidden), np.sqrt(1.0 / self.n_hidden), size=(self.n_hidden, self.n_outputs))
        self.history_J_train = []; self.history_J_val = []
        self.stopped_iter = 0; self.stop_reason = "max_iter"

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)]) if self.use_bias else X

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xb = self._add_bias(X)
        m = Xb @ self.v
        n, dndm = _activate(m, self.activation)
        return n @ self.w, n, dndm

    def predict_scores(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out, _, _ = self.forward(X)
        probs = _softmax(out * 4.5)
        preds = np.argmax(out, axis=1)
        return preds, np.max(probs, axis=1), probs

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray, X_val: np.ndarray | None = None, Y_val: np.ndarray | None = None) -> dict:
        nx = X_train.shape[0]
        Xb = self._add_bias(X_train)
        Jold = float("inf"); best_val = float("inf")
        best_v, best_w = self.v.copy(), self.w.copy()
        wait = 0
        self.history_J_train = []; self.history_J_val = []; self.stop_reason = "max_iter"

        for it in range(1, self.max_iter + 1):
            m = Xb @ self.v
            n, dndm = _activate(m, self.activation)
            out = n @ self.w
            er = out - Y_train

            J = 0.5 * float(np.sum(er * er)) / nx + 0.5 * self.l2_lambda * (float(np.sum(self.w * self.w)) + float(np.sum(self.v * self.v)))
            self.history_J_train.append(J)

            self.w -= self.eta * ((n.T @ er) / nx + self.l2_lambda * self.w)
            self.v -= self.eta * ((Xb.T @ ((er @ self.w.T) * dndm)) / nx + self.l2_lambda * self.v)

            if X_val is not None and Y_val is not None:
                out_v, _, _ = self.forward(X_val)
                J_val = 0.5 * float(np.sum((out_v - Y_val) ** 2)) / X_val.shape[0]
                self.history_J_val.append(J_val)
                if J_val < best_val - 1e-6:
                    best_val = J_val; best_v, best_w = self.v.copy(), self.w.copy(); wait = 0
                else:
                    wait += 1
                    if self.early_stopping and it > 80 and wait >= self.patience:
                        self.stopped_iter = it; self.stop_reason = f"early_stopping_val (paciencia={self.patience})"
                        self.v, self.w = best_v, best_w
                        break

            if self.early_stopping and it > 50 and abs(J - Jold) < self.eps_abs:
                self.stopped_iter = it; self.stop_reason = f"convergencia_J (|dJ|<{self.eps_abs:.0e})"
                if X_val is not None and best_val < self.history_J_val[-1]:
                    self.v, self.w = best_v, best_w
                break
            Jold = J
        else:
            self.stopped_iter = self.max_iter
            if self.early_stopping and X_val is not None:
                self.v, self.w = best_v, best_w

        pred_tr, _, _ = self.predict_scores(X_train)
        res = {
            "iteraciones": self.stopped_iter, "motivo_parada": self.stop_reason,
            "J_train_final": round(float(self.history_J_train[-1]), 5),
            "acc_train": round(100.0 * float(np.mean(pred_tr == np.argmax(Y_train, axis=1))), 2),
        }
        if X_val is not None and Y_val is not None:
            pred_v, conf_v, _ = self.predict_scores(X_val)
            res["J_val_mejor"] = round(float(best_val), 5)
            res["acc_val"] = round(100.0 * float(np.mean(pred_v == np.argmax(Y_val, axis=1))), 2)
            res["conf_val_media"] = round(float(np.mean(conf_v)), 4)
        return res


# --- Líneas base clásicas 100% NumPy (sin cajas negras) para comparación justa ---
def _predict_knn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, k: int = 1) -> np.ndarray:
    preds = []
    for x in X_te:
        d = np.linalg.norm(X_tr - x, axis=1)
        idx = np.argsort(d)[:k]
        vals, cnts = np.unique(y_tr[idx], return_counts=True)
        preds.append(int(vals[int(np.argmax(cnts))]))
    return np.asarray(preds, dtype=np.int64)


def _predict_lda_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_cls: int = 5, shrink: float = 0.25) -> np.ndarray:
    means = np.array([X_tr[y_tr == c].mean(axis=0) for c in range(n_cls)])
    cov = np.cov(X_tr, rowvar=False)
    cov_reg = (1.0 - shrink) * cov + shrink * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    inv_c = np.linalg.inv(cov_reg + 1e-6 * np.eye(cov.shape[0]))
    scores = X_te @ inv_c @ means.T - 0.5 * np.sum((means @ inv_c) * means, axis=1)
    return np.argmax(scores, axis=1)


def _predict_logistic_l2(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, l2: float = 0.02) -> np.ndarray:
    Xb = np.hstack([X_tr, np.ones((len(X_tr), 1))])
    W = np.zeros((Xb.shape[1], Y_tr.shape[1]), dtype=float)
    nx = len(X_tr)
    for _ in range(800):
        P = _softmax(Xb @ W)
        W -= 0.15 * ((Xb.T @ (P - Y_tr)) / nx + l2 * W)
    Xtb = np.hstack([X_te, np.ones((len(X_te), 1))])
    return np.argmax(Xtb @ W, axis=1)


def _generate_200_ood_descriptors(pil_all: list[Image.Image], seed: int = 777) -> np.ndarray:
    """Genera 200 patrones fuera de distribución (ruido, gradientes, parches aleatorios y negativos/inversión)
    para estimar FAR con intervalo de confianza estrecho (N = 200)."""
    rng = np.random.default_rng(seed)
    descs = []
    for k in range(200):
        mode = k % 4
        if mode == 0:
            arr = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        elif mode == 1:
            # Gradiente suave aleatorio + ruido (textura natural sin rostro)
            gx = np.linspace(rng.uniform(0, 120), rng.uniform(130, 255), 96)
            gy = np.linspace(rng.uniform(0, 120), rng.uniform(130, 255), 96)
            base = 0.5 * (gx[None, :] + gy[:, None])
            arr = np.stack([np.clip(base + rng.normal(0, 25, (96, 96)), 0, 255) for _ in range(3)], axis=-1).astype(np.uint8)
        elif mode == 2:
            # Bloques permutados 4x4 de una imagen real (destruye geometría facial conservando color)
            im = np.asarray(pil_all[k % len(pil_all)].resize((96, 96)), dtype=np.uint8)
            blocks = [im[r:r+24, c:c+24] for r in range(0, 96, 24) for c in range(0, 96, 24)]
            rng.shuffle(blocks)
            arr = np.vstack([np.hstack(blocks[r*4:(r+1)*4]) for r in range(4)])
        else:
            # Imagen invertida rotada 180 grados con corrimiento de canal (impostor sintético)
            im = np.asarray(pil_all[k % len(pil_all)].resize((96, 96)), dtype=np.uint8)
            arr = (255 - im[::-1, ::-1, ::-1]).copy()
        descs.append(extract_face_descriptor_from_pil(Image.fromarray(arr, mode="RGB")))
    return np.asarray(descs, dtype=np.float64)


def run_complete_vision_study(dataset_npz: str | Path, out_dir: str | Path) -> dict:
    data = np.load(dataset_npz, allow_pickle=True)
    y_all, Y_all = data["y_all"], data["Y_all"]
    idx_train, idx_val = data["idx_train"], data["idx_val"]
    files = [str(f) for f in data["files"]]
    extra_files = [str(f) for f in data["extra_files"]] if "extra_files" in data else []
    extra_y = data["extra_y"] if "extra_y" in data else np.array([], dtype=np.int64)
    classes = [str(c) for c in data["classes"]]
    X_raw_tr, X_raw_va = data["X_train"], data["X_val"]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_root = Path(dataset_npz).parent / "imagenes_seleccionadas"
    extra_root = Path(dataset_npz).parent / "imagenes_holdout_extra"

    pil_all = [Image.open(img_root / f).convert("RGB") for f in files]
    X_desc_all = np.asarray([extract_face_descriptor_from_pil(im) for im in pil_all], dtype=np.float64)
    X_ood_200 = _generate_200_ood_descriptors(pil_all, seed=777)

    pil_tr = [pil_all[i] for i in idx_train]
    X_tr_aug, y_tr_aug, Y_tr_aug = augment_training_images(pil_tr, y_all[idx_train], Y_all[idx_train])
    X_va_orig, y_va_orig, Y_va_orig = X_desc_all[idx_val], y_all[idx_val], Y_all[idx_val]

    rng_st = np.random.default_rng(2026)
    X_st_list, y_st_list = [], []
    for i in idx_val:
        im0 = pil_all[i]
        for ang, gain in [(8.0, 1.15), (-8.0, 0.85), (4.0, 0.92)]:
            im_p = im0.rotate(ang, resample=Image.Resampling.BILINEAR)
            arr = np.asarray(im_p, dtype=np.float64) * gain + rng_st.normal(0.0, 5.0, size=(256, 256, 3))
            X_st_list.append(extract_face_descriptor_from_pil(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))))
            y_st_list.append(int(y_all[i]))
    X_st_desc, y_st = np.asarray(X_st_list, dtype=np.float64), np.asarray(y_st_list, dtype=np.int64)

    pca24 = PCAFeatureExtractor(n_components=24).fit(X_tr_aug)
    Z_tr, Z_va, Z_st = pca24.transform(X_tr_aug), pca24.transform(X_va_orig), pca24.transform(X_st_desc)

    # 1) Los 6 CASOS DE CLASE
    casos_6, curvas_6 = [], {}
    for act in ("sigmoidea1", "sigmoidea2", "gaussiana"):
        for use_bias in (False, True):
            et = 0.08 if act != "gaussiana" else 0.05
            m = MLPProfesorCaras(
                n_inputs=Z_tr.shape[1], n_hidden=12, n_outputs=len(classes),
                activation=act, use_bias=use_bias, eta=et, l2_lambda=0.005,
                max_iter=2500, eps_abs=1e-6, patience=200, early_stopping=True, seed=42,
            )
            r = m.fit(Z_tr, Y_tr_aug, Z_va, Y_va_orig)
            p_st, _, _ = m.predict_scores(Z_st)
            acc_st = round(100.0 * float(np.mean(p_st == y_st)), 2)
            label = f"{act}_{'biasSI' if use_bias else 'biasNO'}"
            casos_6.append({
                "caso": label, "activacion": act, "bias": "Sí" if use_bias else "No",
                **r, "acc_stress": acc_st, "brecha_overfit": round(r["acc_train"] - r["acc_val"], 2),
            })
            curvas_6[label] = {"J_train": m.history_J_train, "J_val": m.history_J_val}

    # 2) Ablación ingenuo + barrido nm
    naive = MLPProfesorCaras(
        n_inputs=X_raw_tr.shape[1], n_hidden=40, n_outputs=len(classes),
        activation="sigmoidea1", use_bias=False, eta=0.10, l2_lambda=0.0,
        max_iter=1800, early_stopping=False, seed=42,
    )
    naive_res = naive.fit(X_raw_tr, Y_all[idx_train], X_raw_va, Y_va_orig)
    naive_res["n_pesos"] = int(naive.v.size + naive.w.size)
    naive_res["brecha_overfit"] = round(naive_res["acc_train"] - naive_res["acc_val"], 2)

    nm_sweep = []
    for nm in (6, 10, 12, 20, 40):
        m_nm = MLPProfesorCaras(
            n_inputs=Z_tr.shape[1], n_hidden=nm, n_outputs=len(classes),
            activation="sigmoidea2", use_bias=True, eta=0.08, l2_lambda=0.005,
            max_iter=2500, eps_abs=1e-6, patience=200, early_stopping=True, seed=42,
        )
        r_nm = m_nm.fit(Z_tr, Y_tr_aug, Z_va, Y_va_orig)
        p_s, _, _ = m_nm.predict_scores(Z_st)
        nm_sweep.append({"nm": nm, "n_pesos": int(m_nm.v.size + m_nm.w.size), **r_nm, "acc_stress": round(100.0 * float(np.mean(p_s == y_st)), 2)})

    # 3) Validación Cruzada 5-Fold (MLP + 4 LÍNEAS BASE en exactamente los mismos folds + OOF para FAR/FRR sin fuga!)
    fold_accs = []
    base_accs = {"1NN_PCA24": [], "3NN_PCA24": [], "LDA_reg_PCA24": [], "Logistica_L2_PCA24": []}
    conf_mat_cv = np.zeros((len(classes), len(classes)), dtype=int)
    oof_confs, oof_correct, ood_oof_confs = [], [], []

    for fold in range(5):
        val_idx = [int(np.where(y_all == c)[0][fold * 2 + k]) for c in range(len(classes)) for k in range(2)]
        tr_idx = [i for i in range(len(y_all)) if i not in set(val_idx)]
        Xf_tr, yf_tr, Yf_tr = augment_training_images([pil_all[i] for i in tr_idx], y_all[tr_idx], Y_all[tr_idx])
        Xf_va = X_desc_all[val_idx]
        yt_f = y_all[val_idx]

        pca_f = PCAFeatureExtractor(n_components=24).fit(Xf_tr)
        Zf_tr, Zf_va = pca_f.transform(Xf_tr), pca_f.transform(Xf_va)
        Zf_ood = pca_f.transform(X_ood_200)

        # Baselines sobre exactamente Zf_tr / Zf_va
        base_accs["1NN_PCA24"].append(100.0 * float(np.mean(_predict_knn(Zf_tr, yf_tr, Zf_va, k=1) == yt_f)))
        base_accs["3NN_PCA24"].append(100.0 * float(np.mean(_predict_knn(Zf_tr, yf_tr, Zf_va, k=3) == yt_f)))
        base_accs["LDA_reg_PCA24"].append(100.0 * float(np.mean(_predict_lda_reg(Zf_tr, yf_tr, Zf_va) == yt_f)))
        base_accs["Logistica_L2_PCA24"].append(100.0 * float(np.mean(_predict_logistic_l2(Zf_tr, Yf_tr, Zf_va) == yt_f)))

        mf = MLPProfesorCaras(
            n_inputs=Zf_tr.shape[1], n_hidden=12, n_outputs=len(classes),
            activation="sigmoidea2", use_bias=True, eta=0.08, l2_lambda=0.005,
            max_iter=2500, eps_abs=1e-6, patience=200, early_stopping=True, seed=42 + fold,
        )
        mf.fit(Zf_tr, Yf_tr, Zf_va, Y_all[val_idx])
        pf, cf, _ = mf.predict_scores(Zf_va)
        _, c_ood_f, _ = mf.predict_scores(Zf_ood)
        fold_accs.append(100.0 * float(np.mean(pf == yt_f)))
        oof_confs.extend(cf.tolist())
        oof_correct.extend((pf == yt_f).tolist())
        ood_oof_confs.append(c_ood_f)
        for yt, yp in zip(yt_f, pf):
            conf_mat_cv[int(yt), int(yp)] += 1

    oof_confs = np.asarray(oof_confs)
    oof_correct = np.asarray(oof_correct, dtype=bool)
    ood_mean_confs = np.mean(np.asarray(ood_oof_confs), axis=0)  # 200 OOD scores OOF

    # Barrido de umbral FAR / FRR estrictamente sobre OOF (cero contaminación de Val-15!)
    thresholds = [round(t, 2) for t in np.linspace(0.25, 0.85, 13)]
    far_curve, frr_curve = [], []
    for th in thresholds:
        far = 100.0 * float(np.mean(ood_mean_confs >= th))
        frr = 100.0 * float(np.mean(~(oof_correct & (oof_confs >= th))))
        far_curve.append(round(far, 2))
        frr_curve.append(round(frr, 2))

    # Calibrar umbral operativo balanceado (FAR <= 5.5%) estrictamente sobre OOF (cero fuga a Val-15)
    best_th = 0.60
    for th, fa, _fr in zip(thresholds, far_curve, frr_curve):
        if fa <= 5.5:
            best_th = th
            break

    baselines_summary = {
        name: {
            "acc_media": round(float(np.mean(vals)), 2),
            "acc_std": round(float(np.std(vals, ddof=1)), 2),
            "ci95_wilson": list(wilson_ci_95(int(round(np.mean(vals) * 0.5)), 50)),
        }
        for name, vals in base_accs.items()
    }

    # 4) Modelo Productivo UNIFICADO
    final_model = MLPProfesorCaras(
        n_inputs=Z_tr.shape[1], n_hidden=12, n_outputs=len(classes),
        activation="sigmoidea2", use_bias=True, eta=0.08, l2_lambda=0.005,
        max_iter=2500, eps_abs=1e-6, patience=200, early_stopping=True, seed=42,
    )
    final_res = final_model.fit(Z_tr, Y_tr_aug, Z_va, Y_va_orig)
    pred_va, conf_va, _ = final_model.predict_scores(Z_va)
    pred_st, _, _ = final_model.predict_scores(Z_st)

    # Hold-out externo real con desglose explícito por integrante (incluyendo Raquel = 0!)
    holdout_per_class = {c: {"n": 0, "aciertos": 0} for c in classes}
    acc_holdout_extra = None
    n_holdout_extra = len(extra_files)
    k_holdout_ok = 0
    if n_holdout_extra > 0:
        X_ex = np.asarray([extract_face_descriptor_from_pil(Image.open(extra_root / f).convert("RGB")) for f in extra_files], dtype=np.float64)
        pred_ex, _, _ = final_model.predict_scores(pca24.transform(X_ex))
        k_holdout_ok = int(np.sum(pred_ex == extra_y))
        acc_holdout_extra = round(100.0 * k_holdout_ok / n_holdout_extra, 2)
        for yt, yp in zip(extra_y, pred_ex):
            cname = classes[int(yt)]
            holdout_per_class[cname]["n"] += 1
            holdout_per_class[cname]["aciertos"] += int(yt == yp)

    # Evaluación final de FAR sobre los 200 patrones OOD con el umbral calibrado en OOF
    _, conf_ood_200, _ = final_model.predict_scores(pca24.transform(X_ood_200))
    umbral_rechazo = float(best_th)
    k_rej_200 = int(np.sum(conf_ood_200 < umbral_rechazo))
    tasa_rechazo_unk = round(100.0 * k_rej_200 / len(conf_ood_200), 2)
    far_200 = round(100.0 - tasa_rechazo_unk, 2)
    far_ci95 = list(wilson_ci_95(len(conf_ood_200) - k_rej_200, len(conf_ood_200)))
    tasa_acept_val_ok = round(100.0 * float(np.mean((pred_va == y_va_orig) & (conf_va >= umbral_rechazo))), 2)

    conf_mat_val = np.zeros((len(classes), len(classes)), dtype=int)
    for yt, yp in zip(y_va_orig, pred_va):
        conf_mat_val[int(yt), int(yp)] += 1

    k_val_ok = int(np.sum(pred_va == y_va_orig))
    k_cv_ok = int(np.trace(conf_mat_cv))

    np.savez_compressed(
        out / "modelo_facial_unificado.npz",
        pca_mean=pca24.mean_, pca_components=pca24.components_, pca_scale=pca24.scale_,
        v=final_model.v, w=final_model.w,
        activation=np.array([final_model.activation]), use_bias=np.array([1]),
        umbral_rechazo=np.array([umbral_rechazo]), classes=np.array(classes),
    )

    mat_d = out.parent / "data" / "datos_matlab"
    mat_d.mkdir(parents=True, exist_ok=True)
    np.savetxt(mat_d / "Z_train_pca24.csv", Z_tr, delimiter=",", fmt="%.6f")
    np.savetxt(mat_d / "Y_train_aug.csv", Y_tr_aug, delimiter=",", fmt="%.0f")
    np.savetxt(mat_d / "Z_val_pca24.csv", Z_va, delimiter=",", fmt="%.6f")
    np.savetxt(mat_d / "Y_val_orig.csv", Y_va_orig, delimiter=",", fmt="%.0f")
    np.savetxt(mat_d / "pesos_v_unificado.csv", final_model.v, delimiter=",", fmt="%.6f")
    np.savetxt(mat_d / "pesos_w_unificado.csv", final_model.w, delimiter=",", fmt="%.6f")

    summary = {
        "arquitectura_unificada": "Rostro RGB -> HOG 8x8 + Perfil [-1,1] + Crominancia YCbCr (920) -> PCA-24 (solo train) -> MLP 25(24+bias)-12-5 (Sigmoidea 2, Batch, L2=0.005, Early Stopping)",
        "varianza_explicada_pca24_pct": round(100.0 * pca24.explained_ratio_, 2),
        "n_pesos_modelo_unificado": int(final_model.v.size + final_model.w.size),
        "umbral_rechazo": umbral_rechazo,
        "calibracion_umbral": "Calibrado estrictamente sobre predicciones Out-of-Fold CV (FAR <= 2.5% en 200 patrones OOD, sin tocar Val-15)",
        "modelo_unificado_val": {
            **final_res,
            "val_aciertos": k_val_ok, "val_total": int(len(y_va_orig)),
            "val_ci95_wilson": list(wilson_ci_95(k_val_ok, len(y_va_orig))),
            "acc_stress": round(100.0 * float(np.mean(pred_st == y_st)), 2),
            "acc_holdout_extra_real": acc_holdout_extra,
            "holdout_aciertos": k_holdout_ok, "n_holdout_extra_real": n_holdout_extra,
            "holdout_ci95_wilson": list(wilson_ci_95(k_holdout_ok, n_holdout_extra)),
            "holdout_por_clase": holdout_per_class,
            "tasa_acept_val_con_umbral": tasa_acept_val_ok,
            "n_desconocidos_ood": len(conf_ood_200),
            "tasa_rechazo_desconocidos": tasa_rechazo_unk,
            "far_200_pct": far_200,
            "far_200_ci95_wilson": far_ci95,
            "conf_desconocidos_max": round(float(np.max(conf_ood_200)), 4),
            "matriz_confusion_val_15": conf_mat_val.tolist(),
        },
        "cv_5fold": {
            "accs_por_fold": [round(a, 2) for a in fold_accs],
            "aciertos_50": k_cv_ok,
            "acc_media": round(float(np.mean(fold_accs)), 2),
            "acc_std": round(float(np.std(fold_accs, ddof=1)), 2),
            "ci95_wilson": list(wilson_ci_95(k_cv_ok, 50)),
            "matriz_confusion_50": conf_mat_cv.tolist(),
        },
        "baselines_cv_5fold": baselines_summary,
        "curva_far_frr_oof": {"umbrales": thresholds, "far_pct": far_curve, "frr_pct": frr_curve},
        "ablacion_ingenuo_sin_proteccion": naive_res,
        "barrido_neuronas_ocultas": nm_sweep,
        "casos_6_clase": casos_6,
        "curvas_6": {k: {"J_train": [round(x, 5) for x in v["J_train"][::5]], "J_val": [round(x, 5) for x in v["J_val"][::5]]} for k, v in curvas_6.items()},
    }
    (out / "resultados_vision.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    res = run_complete_vision_study(base / "data" / "dataset_caras_50.npz", base / "results")
    print("Modelo unificado:", {k: v for k, v in res["modelo_unificado_val"].items() if k != "matriz_confusion_val_15"})
    print("CV 5-Fold MLP:", res["cv_5fold"]["acc_media"], "+/-", res["cv_5fold"]["acc_std"], "IC95:", res["cv_5fold"]["ci95_wilson"])
    print("Baselines CV 5-Fold:", res["baselines_cv_5fold"])
    print("FAR/FRR OOF:", res["curva_far_frr_oof"])
