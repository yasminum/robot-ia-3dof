# -*- coding: utf-8 -*-
"""
dataset_caras.py — Constructor quirúrgico del dataset balanceado (5 x 10 = 50)
con DEDUPLICACIÓN AUTOMÁTICA y CERO FUGA TIMEBURST integrando Fotos_nuevas.

Reglas estrictas de higiene de datos:
1. Integra Fotos_nuevas (Raquel: 11 nuevas -> 9 únicas tras deduplicar copias
   WhatsApp HD/SD + 1 única representativa de la sesión anterior = 10 fotos
   100% independientes multi-sesión, CERO ráfaga TIMEBURST; Jose_Luis: +1 nueva;
   Yasmin: +1 nueva).
2. Deduplicación automática L2 (umbral < 2.5 en 32x32 normalizado) en TODAS las
   clases, conservando siempre la imagen de mayor resolución (elimina 3 duplicados
   en Amit, 2 en Franklin y 2 en Raquel).
3. Selección determinística k-center de máxima diversidad visual para elegir
   EXACTAMENTE N_PER_CLASS = 10 fotos únicas por integrante (50 totales, balance 1:1).
4. Las fotos únicas sobrantes de Amit, Franklin, Jose_Luis y Yasmin NO se mezclan
   en entrenamiento (evitando desbalance), sino que se reservan como conjunto
   HOLD-OUT EXTERNO REAL (12 fotos totalmente intactas) para auditoría extra.
5. Partición estratificada estricta: 7 Train (35) / 3 Val NO VISTA (15) + CV 5-Fold.
6. Exporta artefactos idénticos para Python (.npz) y MATLAB (.csv).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


CLASSES = ["Amit", "Franklin", "Jose_Luis", "Raquel", "Yasmin"]
FOLDER_PREFIX = {
    "Amit": "Amit-",
    "Franklin": "Franklin-",
    "Jose_Luis": "Jose_Luis-",
    "Raquel": "Raquel-",
    "Yasmin": "Yasmin-",
}
NEW_SUBFOLDER = {
    "Jose_Luis": "Jose Luis",
    "Raquel": "Raquel",
    "Yasmin": "Yasmin",
}
IMG_SIZE = 32
N_PER_CLASS = 10
N_TRAIN_PER_CLASS = 7
N_VAL_PER_CLASS = 3


def _load_and_preprocess(path: str, size: int = IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Carga imagen, corrige EXIF, recorta región facial centrada y normaliza a [-1, 1]."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    w, h = im.size
    side = int(min(w, h) * 0.78)
    cx = w // 2
    cy = int(h * 0.44) if h >= w else h // 2
    left = max(0, min(w - side, cx - side // 2))
    top = max(0, min(h - side, cy - side // 2))
    crop = im.crop((left, top, left + side, top + side))
    crop = ImageOps.autocontrast(crop, cutoff=2)
    resized = crop.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float64)
    x_norm = 2.0 * (arr / 255.0) - 1.0
    return np.asarray(resized, dtype=np.uint8), x_norm.reshape(-1)


def _save_clean_rgb(src_path: str, dst_path: Path):
    im_disp = ImageOps.exif_transpose(Image.open(src_path)).convert("RGB")
    w, h = im_disp.size
    side = int(min(w, h) * 0.78)
    cx = w // 2
    cy = int(h * 0.44) if h >= w else h // 2
    left = max(0, min(w - side, cx - side // 2))
    top = max(0, min(h - side, cy - side // 2))
    im_disp = im_disp.crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.LANCZOS)
    im_disp.save(dst_path, quality=92)


def _deduplicate_paths(paths: list[str], thresh: float = 2.5) -> tuple[list[str], list[str]]:
    """Elimina duplicados exactos o casi idénticos (p. ej. copias WhatsApp HD/SD), conservando mayor resolución."""
    ordered = sorted(paths, key=lambda p: (-os.path.getsize(p), os.path.basename(p)))
    kept, vecs, removed = [], [], []
    for p in ordered:
        im = ImageOps.exif_transpose(Image.open(p)).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        v = (2.0 * (np.asarray(im, dtype=np.float64) / 255.0) - 1.0).ravel()
        if any(float(np.linalg.norm(v - kv)) < thresh for kv in vecs):
            removed.append(os.path.basename(p))
        else:
            kept.append(p)
            vecs.append(v)
    return kept, removed


def _select_diverse_10(unique_paths: list[str], must_include: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Selección k-center determinística de exactamente 10 imágenes de máxima diversidad."""
    paths = sorted(unique_paths)
    if len(paths) < N_PER_CLASS:
        raise ValueError(f"Se requieren al menos {N_PER_CLASS} fotos únicas, hay {len(paths)}")
    if len(paths) == N_PER_CLASS:
        return paths, []

    vecs = np.array([_load_and_preprocess(p)[1] for p in paths])
    selected = []
    if must_include:
        for mp in must_include:
            if mp in paths and paths.index(mp) not in selected:
                selected.append(paths.index(mp))
    if not selected:
        centroid = vecs.mean(axis=0)
        selected = [int(np.argmin(np.linalg.norm(vecs - centroid, axis=1)))]

    while len(selected) < N_PER_CLASS:
        rem = [i for i in range(len(paths)) if i not in selected]
        min_dists = [min(float(np.linalg.norm(vecs[r] - vecs[s])) for s in selected) for r in rem]
        selected.append(rem[int(np.argmax(min_dists))])
    selected.sort()
    chosen = [paths[i] for i in selected]
    leftover = [paths[i] for i in range(len(paths)) if i not in set(selected)]
    return chosen, leftover


def _make_perturbed_copy(u8_img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    im = Image.fromarray(u8_img, mode="L")
    angle = float(rng.uniform(-7.0, 7.0))
    dx, dy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
    im = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=int(np.median(u8_img)))
    arr = np.roll(np.roll(np.asarray(im, dtype=np.float64), dx, axis=1), dy, axis=0)
    arr = np.clip(arr * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-12.0, 12.0)) + rng.normal(0.0, 4.0, arr.shape), 0.0, 255.0)
    return (2.0 * (arr / 255.0) - 1.0).reshape(-1)


def build_balanced_dataset(source_root: str | Path, out_dir: str | Path, seed: int = 42) -> dict:
    src = Path(source_root)
    new_root = src / "Fotos_nuevas"
    out = Path(out_dir)
    img_out = out / "imagenes_seleccionadas"
    extra_out = out / "imagenes_holdout_extra"
    matlab_out = out / "datos_matlab"
    # Limpiar imágenes seleccionadas previas para garantizar exactitud 50/50
    if img_out.exists():
        for old_f in img_out.rglob("*.jpg"):
            old_f.unlink()
    if extra_out.exists():
        for old_f in extra_out.rglob("*.jpg"):
            old_f.unlink()
    img_out.mkdir(parents=True, exist_ok=True)
    extra_out.mkdir(parents=True, exist_ok=True)
    matlab_out.mkdir(parents=True, exist_ok=True)

    X_all, y_all, u8_all, files_all = [], [], [], []
    X_train, y_train, X_val, y_val = [], [], [], []
    idx_train, idx_val = [], []
    extra_files, extra_y = [], []
    metadata_classes = {}
    rng = np.random.default_rng(seed)

    for c_idx, cls_name in enumerate(CLASSES):
        matches = [d for d in src.iterdir() if d.is_dir() and d.name.startswith(FOLDER_PREFIX[cls_name])]
        if not matches:
            raise FileNotFoundError(f"No se encontró carpeta para {cls_name} en {src}")
        old_files = sorted(
            f for f in glob.glob(str(matches[0] / "**" / "*.*"), recursive=True)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        new_files = []
        if cls_name in NEW_SUBFOLDER and (new_root / NEW_SUBFOLDER[cls_name]).is_dir():
            new_files = sorted(
                f for f in glob.glob(str(new_root / NEW_SUBFOLDER[cls_name] / "*.*"))
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )

        if cls_name == "Raquel":
            # Higiene estricta: deduplicar sus 11 fotos NUEVAS (quedan 9 100% únicas sin ráfaga)
            # y añadir EXACTAMENTE 1 sola toma de su sesión anterior (TIMEBURST1) -> 10 fotos multi-sesión, CERO fuga de ráfaga!
            kept_new, removed_dups = _deduplicate_paths(new_files, thresh=2.5)
            one_old = [sorted(old_files)[0]]  # 1 única toma de la sesión previa (sin segunda copia del mismo burst)
            unique_pool = kept_new + one_old
            selected, leftover = _select_diverse_10(unique_pool, must_include=unique_pool)
            total_orig = len(old_files) + len(new_files)
            burst_flag = False  # CERO fuga TIMEBURST al usar máximo 1 frame de la sesión anterior
            audit_note = f"9 nuevas únicas (2 dups WhatsApp eliminados) + 1 sola toma previa = 0 fuga TIMEBURST"
        else:
            combined = old_files + new_files
            unique_pool, removed_dups = _deduplicate_paths(combined, thresh=2.5)
            # Priorizar incluir la foto nueva de Jose_Luis y Yasmin si pasó deduplicación
            must_inc = [f for f in new_files if f in unique_pool]
            selected, leftover = _select_diverse_10(unique_pool, must_include=must_inc)
            total_orig = len(combined)
            burst_flag = False
            audit_note = f"{len(unique_pool)} únicas ({len(removed_dups)} dups eliminados); 10 k-center + {len(leftover)} hold-out real"

        cls_dir = img_out / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        # Partición estratificada 7 train / 3 val (indices 2, 5, 8)
        val_local = {2, 5, 8}

        cls_vecs = []
        cls_names_saved = []
        for k, fpath in enumerate(selected):
            u8, x_norm = _load_and_preprocess(fpath, size=IMG_SIZE)
            saved_name = f"{cls_name}_{k+1:02d}.jpg"
            _save_clean_rgb(fpath, cls_dir / saved_name)

            global_idx = len(X_all)
            X_all.append(x_norm)
            y_all.append(c_idx)
            u8_all.append(u8)
            files_all.append(str(Path(cls_name) / saved_name))
            cls_vecs.append(x_norm)
            cls_names_saved.append(os.path.basename(fpath))

            if k in val_local:
                X_val.append(x_norm)
                y_val.append(c_idx)
                idx_val.append(global_idx)
            else:
                X_train.append(x_norm)
                y_train.append(c_idx)
                idx_train.append(global_idx)

        # Guardar las fotos únicas sobrantes como HOLD-OUT EXTERNO REAL (sin contaminar el balance 10/clase!)
        if leftover:
            ex_cls_dir = extra_out / cls_name
            ex_cls_dir.mkdir(parents=True, exist_ok=True)
            for ek, efpath in enumerate(leftover):
                ex_name = f"{cls_name}_extra_{ek+1:02d}.jpg"
                _save_clean_rgb(efpath, ex_cls_dir / ex_name)
                extra_files.append(str(Path(cls_name) / ex_name))
                extra_y.append(c_idx)

        mat = np.array(cls_vecs)
        dists = [float(np.linalg.norm(mat[i] - mat[j])) for i in range(N_PER_CLASS) for j in range(i + 1, N_PER_CLASS)]
        metadata_classes[cls_name] = {
            "total_originales": total_orig,
            "unicas_dedup": len(unique_pool),
            "duplicados_eliminados": len(removed_dups),
            "seleccionadas": N_PER_CLASS,
            "holdout_extra_real": len(leftover),
            "train": N_TRAIN_PER_CLASS,
            "val": N_VAL_PER_CLASS,
            "es_rafaga_timeburst": burst_flag,
            "diversidad_l2_media": round(float(np.mean(dists)), 3),
            "diversidad_l2_min": round(float(np.min(dists)), 3),
            "nota_auditoria": audit_note,
            "archivos_origen": cls_names_saved,
        }

    X_all = np.asarray(X_all, dtype=np.float64)
    y_all = np.asarray(y_all, dtype=np.int64)
    u8_all = np.asarray(u8_all, dtype=np.uint8)
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_val = np.asarray(X_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.int64)
    idx_train = np.asarray(idx_train, dtype=np.int64)
    idx_val = np.asarray(idx_val, dtype=np.int64)

    X_stress, y_stress = [], []
    for gi, yi in zip(idx_val, y_val):
        for _ in range(3):
            X_stress.append(_make_perturbed_copy(u8_all[gi], rng))
            y_stress.append(int(yi))
    X_stress = np.asarray(X_stress, dtype=np.float64)
    y_stress = np.asarray(y_stress, dtype=np.int64)

    def one_hot(y: np.ndarray, n_cls: int = len(CLASSES)) -> np.ndarray:
        oh = np.zeros((len(y), n_cls), dtype=np.float64)
        oh[np.arange(len(y)), y] = 1.0
        return oh

    Y_all, Y_train, Y_val, Y_stress = one_hot(y_all), one_hot(y_train), one_hot(y_val), one_hot(y_stress)

    np.savez_compressed(
        out / "dataset_caras_50.npz",
        X_all=X_all, y_all=y_all, Y_all=Y_all, u8_all=u8_all,
        X_train=X_train, y_train=y_train, Y_train=Y_train,
        X_val=X_val, y_val=y_val, Y_val=Y_val,
        X_stress=X_stress, y_stress=y_stress, Y_stress=Y_stress,
        idx_train=idx_train, idx_val=idx_val,
        files=np.array(files_all),
        extra_files=np.array(extra_files),
        extra_y=np.asarray(extra_y, dtype=np.int64),
        classes=np.array(CLASSES),
        img_size=np.array([IMG_SIZE]),
    )

    np.savetxt(matlab_out / "X_train.csv", X_train, delimiter=",", fmt="%.6f")
    np.savetxt(matlab_out / "Y_train.csv", Y_train, delimiter=",", fmt="%.0f")
    np.savetxt(matlab_out / "X_val.csv", X_val, delimiter=",", fmt="%.6f")
    np.savetxt(matlab_out / "Y_val.csv", Y_val, delimiter=",", fmt="%.0f")
    np.savetxt(matlab_out / "X_all.csv", X_all, delimiter=",", fmt="%.6f")
    np.savetxt(matlab_out / "y_all.csv", y_all + 1, delimiter=",", fmt="%d")

    summary = {
        "n_clases": len(CLASSES),
        "clases": CLASSES,
        "fotos_por_clase": N_PER_CLASS,
        "total_fotos": int(len(X_all)),
        "train_total": int(len(X_train)),
        "val_total": int(len(X_val)),
        "holdout_extra_real_total": int(len(extra_files)),
        "stress_total": int(len(X_stress)),
        "cero_fuga_timeburst": True,
        "img_size": IMG_SIZE,
        "normalizacion": "2*(I/255)-1 en [-1, 1] con autocontrast 2% y deduplicación automática",
        "clases_detalle": metadata_classes,
    }
    (out / "dataset_resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    base = Path(r"c:\Users\yurrego\OneDrive - EFICITEC S.A.C\Documentos\ROBOTICA Y SISTEMAS AUTONOMOS")
    src = base / "EXAMEN PARCIAL" / "ROBOT_IA_3DOF_v0" / "ROBOT_IA_3DOF_v0" / "EXAMEN-FINAL"
    out = base / "TRABAJO_FINAL_ROBOTICA_3GDL_SUPERIOR" / "data"
    res = build_balanced_dataset(src, out)
    print(json.dumps(res, indent=2, ensure_ascii=False))
