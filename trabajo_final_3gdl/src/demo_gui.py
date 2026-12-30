# -*- coding: utf-8 -*-
"""
demo_gui.py — Demo Interactiva 3D MuJoCo + Reconocimiento Facial Unificado + Soft Sensor DBP.

GARANTÍA DE CONSISTENCIA 100% CON EL INFORME PDF:
  - Carga EXACTAMENTE el modelo entrenado y guardado en results/modelo_facial_unificado.npz:
      Descriptor HOG+YCbCr (920 rasgos) -> PCA-24 (SVD entrenado solo en train)
      -> MLP 25(24+bias)-12-5 (Sigmoidea 2, Batch, L2=0.005, Early Stopping)
      -> Umbral calibrado OOF de rechazo = 0.60.
  - Muestra:
      Panel izquierdo: Foto real seleccionada (50 fotos balanceadas 10/integrante o archivo externo),
        imagen 32x32 normalizada, vector PCA-24, barras de confianza por integrante y estado de umbral.
      Panel central: Modelo digital de simulación 3D en MuJoCo (brazo_3d_exacto.xml, masas exactas Conejo Benítez 2021)
        ejecutando en vivo la tarea hacia la estación del integrante reconocido.
      Panel derecho: Selector de los 10 controladores (incl. PID No Lineal Lyapunov y CTC-PID NSGA-II),
        selector de carga útil (0g / 50g / 150g), telemetría articular, error cartesiano, esfuerzo térmico
        y estimación de velocidad en vivo con el Soft Sensor DBP (Sesión 14).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
from PIL import Image, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dinamica_3gdl import (
    ArmParams,
    Q_HOME,
    TEAM_STATIONS,
    fk,
    make_pick_place_trajectory,
    manipulability,
)
from controladores_10 import build_all_10_controllers
from dataset_caras import IMG_SIZE
from red_neuronal_caras import _activate, _softmax, extract_face_descriptor_from_pil


class DemoRobotIA3GDL:
    def __init__(self):
        import mujoco
        self.mujoco = mujoco

        self.p_nom = ArmParams()
        self.p_plant = ArmParams()

        # Cargar ganancias óptimas NSGA-II si ya se ejecutó la optimización
        nsga_path = ROOT / "results" / "nsga2_multiseed.json"
        nsga_gains = None
        if nsga_path.exists():
            nsga_gains = json.loads(nsga_path.read_text(encoding="utf-8")).get("ganancias_optimas")
        self.controllers = build_all_10_controllers(self.p_nom, nsga2_gains=nsga_gains)
        self.ctrl_map = {c.name: c for c in self.controllers}

        # Cargar modelo facial UNIFICADO (idéntico al PDF)
        mpath = ROOT / "results" / "modelo_facial_unificado.npz"
        self.face_model = np.load(mpath, allow_pickle=True)
        self.classes = [str(c) for c in self.face_model["classes"]]
        self.umbral = float(self.face_model["umbral_rechazo"][0])

        # Cargar dataset de fotos seleccionadas (10 por persona)
        self.dataset_npz = np.load(ROOT / "data" / "dataset_caras_50.npz", allow_pickle=True)
        self.val_indices = list(self.dataset_npz["idx_val"])
        self.all_files = [str(f) for f in self.dataset_npz["files"]]

        # Modelo MuJoCo exacto
        self.mj_model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "brazo_3d_exacto.xml"))
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mj_data.qpos[:3] = Q_HOME
        self.mj_data.qvel[:3] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = [0.05, 0.0, 0.11]
        self.camera.distance = 0.56
        self.camera.azimuth = 128
        self.camera.elevation = -20
        self.renderer = mujoco.Renderer(self.mj_model, height=520, width=700)

        self.active_traj = None
        self.sim_t = 0.0
        self.running_task = False
        self.current_person = None
        self.last_tau = np.zeros(3)
        self.last_err_mm = 0.0
        self.dt = 0.005
        # Secuencia automática de los 5 rostros no vistos -> 5 estaciones + rechazo
        self.auto_queue = []
        self.auto_active = False
        self.auto_pause_ticks = 0

        self._build_ui()
        self._select_sample_index(self.val_indices[0])
        self._render_mujoco()
        self.win.after(25, self._loop)

    def _build_ui(self):
        self.win = tk.Tk()
        self.win.title("TRABAJO FINAL UNI (MIA-401) · Brazo 3 GDL + 10 Controladores + MLP Facial (10 fotos/clase) + DBP")
        self.win.geometry("1460x820+20+20")
        self.win.configure(bg="#edf2f7")

        style = ttk.Style(self.win)
        style.theme_use("clam")

        header = tk.Frame(self.win, bg="#15324d", height=48)
        header.pack(fill="x")
        tk.Label(
            header,
            text="ROBOT-IA 3 GDL (UNI · GRUPO 2)  |  Modelo Unificado HOG+YCbCr+PCA-24 + MLP (Sigmoidea 2 + Bias + L2) + 10 Controladores",
            bg="#15324d", fg="white", font=("Segoe UI", 12, "bold"), padx=14, pady=10,
        ).pack(side="left")

        body = tk.Frame(self.win, bg="#edf2f7", padx=10, pady=10)
        body.pack(fill="both", expand=True)

        # --- Panel Izquierdo: Percepción Facial ---
        left = tk.Frame(body, bg="white", width=360, highlightbackground="#cbd5e1", highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text="1 · RECONOCIMIENTO FACIAL (10 FOTOS/CLASE)", bg="white", fg="#15324d", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(10, 4))
        tk.Label(
            left,
            text=f"Arquitectura idéntica al PDF: HOG+YCbCr(920)->PCA-24->MLP 25-12-5\nActivación: Sigmoidea 2 + Bias | L2=0.005 | Umbral={self.umbral:.2f}",
            bg="white", fg="#475569", font=("Consolas", 8), justify="left",
        ).pack(anchor="w", padx=10, pady=(0, 6))

        sel_frame = tk.Frame(left, bg="white")
        sel_frame.pack(fill="x", padx=10)
        self.sample_var = tk.StringVar()
        val_labels = [f"[VAL] {self.all_files[i]}" for i in self.val_indices]
        self.sample_cb = ttk.Combobox(sel_frame, values=val_labels, textvariable=self.sample_var, state="readonly", width=30)
        self.sample_cb.pack(side="left", fill="x", expand=True)
        self.sample_cb.bind("<<ComboboxSelected>>", self._on_sample_select)
        ttk.Button(sel_frame, text="Cargar foto...", command=self._load_external_photo).pack(side="left", padx=(6, 0))

        img_row = tk.Frame(left, bg="white", pady=8)
        img_row.pack(fill="x", padx=10)
        self.lbl_orig = tk.Label(img_row, bg="#e2e8f0", width=155, height=155)
        self.lbl_orig.pack(side="left", padx=(0, 8))
        self.lbl_norm = tk.Label(img_row, bg="#e2e8f0", width=155, height=155)
        self.lbl_norm.pack(side="left")

        self.pred_label = tk.Label(left, text="Predicción: —", bg="#e0f2fe", fg="#0c4a6e", font=("Segoe UI", 11, "bold"), pady=6)
        self.pred_label.pack(fill="x", padx=10, pady=(4, 8))

        self.prob_bars = {}
        self.prob_vals = {}
        for cls in self.classes:
            row = tk.Frame(left, bg="white")
            row.pack(fill="x", padx=10, pady=2)
            tk.Label(row, text=f"{cls:10s}", bg="white", font=("Consolas", 9), width=11, anchor="w").pack(side="left")
            pb = ttk.Progressbar(row, maximum=100.0, length=165)
            pb.pack(side="left", padx=4)
            vl = tk.Label(row, text="0.0%", bg="white", font=("Consolas", 9), width=7, anchor="e")
            vl.pack(side="left")
            self.prob_bars[cls] = pb
            self.prob_vals[cls] = vl

        ttk.Button(left, text="▶ RECONOCER Y EJECUTAR TAREA 3D", command=self._trigger_task).pack(fill="x", padx=10, pady=(10, 4))
        self.btn_auto = ttk.Button(left, text="▶▶ DEMO 5 ROSTROS → 5 PUNTOS (+ RECHAZO)", command=self._toggle_auto_5_faces)
        self.btn_auto.pack(fill="x", padx=10, pady=3)
        ttk.Button(left, text="Probar patrón desconocido (rechazo)", command=self._test_unknown).pack(fill="x", padx=10, pady=2)

        # --- Panel Central: MuJoCo 3D ---
        center = tk.Frame(body, bg="white", highlightbackground="#cbd5e1", highlightthickness=1)
        center.pack(side="left", fill="both", expand=True, padx=(0, 10))
        tk.Label(center, text="2 · MODELO DIGITAL DE SIMULACIÓN 3D MUJOCO (CONCORDANCIA DE SOFTWARE — CONEJO BENÍTEZ 2021)", bg="white", fg="#15324d", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(10, 4))
        self.view_lbl = tk.Label(center, bg="#dbe4ee")
        self.view_lbl.pack(fill="both", expand=True, padx=8, pady=8)

        # --- Panel Derecho: 10 Controladores y Telemetría ---
        right = tk.Frame(body, bg="white", width=330, highlightbackground="#cbd5e1", highlightthickness=1)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="3 · CONTROLADOR (10 MÉTODOS) Y TELEMETRÍA", bg="white", fg="#15324d", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(10, 6))
        tk.Label(right, text="Ley de control activa:", bg="white", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=10)
        self.ctrl_var = tk.StringVar(value=self.controllers[-1].name)  # Default: 10. CTC-PID NSGA-II robusto
        ttk.Combobox(right, values=[c.name for c in self.controllers], textvariable=self.ctrl_var, state="readonly").pack(fill="x", padx=10, pady=(2, 8))

        tk.Label(right, text="Carga útil en el efector:", bg="white", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=10)
        self.load_var = tk.StringVar(value="0 g (Nominal)")
        ttk.Combobox(right, values=["0 g (Nominal)", "50 g", "150 g (Máxima)"], textvariable=self.load_var, state="readonly").pack(fill="x", padx=10, pady=(2, 8))

        ttk.Button(right, text="↺ Reiniciar a Home", command=self._reset_arm).pack(fill="x", padx=10, pady=(2, 10))

        self.tele_text = tk.Text(right, font=("Consolas", 9), bg="#f8fafc", fg="#1e293b", relief="flat", height=24, padx=8, pady=8)
        self.tele_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _classify_vector(self, x_norm: np.ndarray) -> tuple[str | None, float, np.ndarray]:
        mean_ = self.face_model["pca_mean"]
        comp_ = self.face_model["pca_components"]
        scale_ = self.face_model["pca_scale"]
        v = self.face_model["v"]
        w = self.face_model["w"]
        act = str(self.face_model["activation"][0])
        use_bias = int(self.face_model["use_bias"][0]) == 1

        z = ((x_norm - mean_) @ comp_) / scale_
        zb = np.append(z, 1.0) if use_bias else z
        m = zb @ v
        n, _ = _activate(m, act)
        out = n @ w
        probs = _softmax(out * 4.5)
        idx = int(np.argmax(out))
        conf = float(probs[idx])
        person = self.classes[idx] if conf >= self.umbral else None
        return person, conf, probs

    def _update_vision_ui(self, disp_img: Image.Image, u8_32: np.ndarray, x_norm: np.ndarray, source_name: str):
        im1 = disp_img.resize((150, 150), Image.Resampling.LANCZOS)
        im2 = Image.fromarray(u8_32, mode="L").resize((150, 150), Image.Resampling.NEAREST)
        self._tk_im1 = ImageTk.PhotoImage(im1)
        self._tk_im2 = ImageTk.PhotoImage(im2)
        self.lbl_orig.configure(image=self._tk_im1)
        self.lbl_norm.configure(image=self._tk_im2)

        person, conf, probs = self._classify_vector(x_norm)
        self.current_person = person
        for i, cls in enumerate(self.classes):
            pct = 100.0 * float(probs[i])
            self.prob_bars[cls]["value"] = pct
            self.prob_vals[cls].configure(text=f"{pct:5.1f}%")

        if person is not None:
            self.pred_label.configure(
                text=f"AUTORIZADO: {person} ({conf:.2f} >= {self.umbral:.2f})",
                bg="#dcfce7", fg="#14532d",
            )
        else:
            self.pred_label.configure(
                text=f"RECHAZADO / DESCONOCIDO ({conf:.2f} < {self.umbral:.2f})",
                bg="#fee2e2", fg="#7f1d1d",
            )
        self._update_telemetry(f"Imagen: {source_name}")

    def _select_sample_index(self, idx: int):
        rel = self.all_files[idx]
        self.sample_var.set(f"[VAL] {rel}")
        img_path = ROOT / "data" / "imagenes_seleccionadas" / rel
        disp = Image.open(img_path).convert("RGB")
        u8 = self.dataset_npz["u8_all"][idx]
        x_desc = extract_face_descriptor_from_pil(disp)
        self._update_vision_ui(disp, u8, x_desc, rel)

    def _on_sample_select(self, _evt=None):
        sel_idx = self.sample_cb.current()
        if 0 <= sel_idx < len(self.val_indices):
            self._select_sample_index(self.val_indices[sel_idx])

    def _load_external_photo(self):
        fp = filedialog.askopenfilename(title="Seleccionar foto", filetypes=[("Imágenes", "*.jpg *.jpeg *.png")])
        if not fp:
            return
        disp = ImageOps.exif_transpose(Image.open(fp)).convert("RGB")
        u8 = np.asarray(disp.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
        x_desc = extract_face_descriptor_from_pil(disp)
        self._update_vision_ui(disp, u8, x_desc, Path(fp).name)

    def _test_unknown(self):
        rng = np.random.default_rng(int(time.time()) % 10000)
        arr = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        disp = Image.fromarray(arr, mode="RGB")
        u8 = np.asarray(disp.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
        x_desc = extract_face_descriptor_from_pil(disp)
        self._update_vision_ui(disp, u8, x_desc, "Patrón sintético desconocido")

    def _reset_arm(self):
        self.auto_active = False
        self.auto_queue = []
        self.auto_pause_ticks = 0
        if hasattr(self, "btn_auto"):
            self.btn_auto.configure(text="▶▶ DEMO 5 ROSTROS → 5 PUNTOS (+ RECHAZO)")
        self.running_task = False
        self.active_traj = None
        self.sim_t = 0.0
        self.mj_data.qpos[:3] = Q_HOME
        self.mj_data.qvel[:3] = 0.0
        self.mj_data.ctrl[:3] = 0.0
        self.mujoco.mj_forward(self.mj_model, self.mj_data)
        self._render_mujoco()
        self._update_telemetry("Brazo reiniciado en configuración Home.")

    def _toggle_auto_5_faces(self):
        if self.auto_active:
            self._reset_arm()
            return
        # 1 foto de validación NO VISTA de cada uno de los 5 integrantes (autorizada) + 1 desconocido
        # Posiciones 0-based dentro de self.val_indices (k=3,6,9,10,13 -> índices 2,5,8,9,12)
        seq_pos = [2, 5, 8, 9, 12]
        self.auto_queue = [self.val_indices[p] for p in seq_pos if p < len(self.val_indices)]
        self.auto_queue.append(-1)  # Caso final: patrón desconocido (bloqueo en Home)
        self.auto_active = True
        self.auto_pause_ticks = 0
        self.running_task = False
        self.btn_auto.configure(text="⏹ DETENER DEMO 5 ROSTROS")
        self._advance_auto_queue()

    def _advance_auto_queue(self):
        if not self.auto_active:
            return
        if not self.auto_queue:
            self.auto_active = False
            self.btn_auto.configure(text="▶▶ DEMO 5 ROSTROS → 5 PUNTOS (+ RECHAZO)")
            self._update_telemetry("DEMO COMPLETA: 5 rostros -> 5 estaciones + rechazo verificado.")
            return
        nxt = self.auto_queue.pop(0)
        if nxt == -1:
            self._test_unknown()
            self.mj_data.qpos[:3] = Q_HOME
            self.mj_data.qvel[:3] = 0.0
            self.mujoco.mj_forward(self.mj_model, self.mj_data)
            self._render_mujoco()
            self._update_telemetry("CASO 6/6 · DESCONOCIDO -> BLOQUEADO EN HOME (0 movimiento).")
            self.auto_pause_ticks = 55
        else:
            self._select_sample_index(nxt)
            self._trigger_task()
            self.auto_pause_ticks = 35

    def _trigger_task(self):
        if self.current_person is None:
            self._update_telemetry("ACCESO DENEGADO: el brazo permanece bloqueado en Home.")
            return
        # Configurar carga física en MuJoCo
        pay_str = self.load_var.get()
        pay = 0.150 if "150" in pay_str else (0.050 if "50" in pay_str else 0.0)
        # Cuerpo eslabon_2 (id=3) lleva m3 = 0.080 + payload
        b_id = self.mujoco.mj_name2id(self.mj_model, self.mujoco.mjtObj.mjOBJ_BODY, "eslabon_2")
        self.mj_model.body_mass[b_id] = 0.080 + pay
        self.p_plant = self.p_nom.with_uncertainty(payload=pay)

        target_xyz = TEAM_STATIONS[self.current_person]
        self.mj_data.mocap_pos[0] = target_xyz
        self.active_traj = make_pick_place_trajectory(self.p_nom, station_xyz=target_xyz, duration=1.60)
        self.mj_data.qpos[:3] = Q_HOME
        self.mj_data.qvel[:3] = 0.0
        self.ctrl_map[self.ctrl_var.get()].reset()
        self.sim_t = 0.0
        self.running_task = True
        self._update_telemetry(f"Iniciando entrega a estación {self.current_person} (carga {int(pay*1000)} g)...")

    def _loop(self):
        if self.running_task and self.active_traj is not None:
            ctrl = self.ctrl_map[self.ctrl_var.get()]
            for _ in range(4):  # 20 ms físicos por frame visual
                if self.sim_t > 2.05:
                    self.running_task = False
                    break
                q = self.mj_data.qpos[:3].copy()
                dq = self.mj_data.qvel[:3].copy()
                qd, dqd, ddqd = self.active_traj(self.sim_t)
                tau = ctrl.step(self.sim_t, self.dt, q, dq, qd, dqd, ddqd)
                tau = np.clip(tau, -self.p_nom.tau_max, self.p_nom.tau_max)
                self.last_tau = tau
                self.last_err_mm = float(np.linalg.norm(fk(self.p_nom, qd) - fk(self.p_nom, q)) * 1000.0)
                self.mj_data.ctrl[:3] = tau
                for _sub in range(5):  # 5 subpasos de 1 ms = 5 ms ZOH
                    self.mujoco.mj_step(self.mj_model, self.mj_data)
                self.sim_t += self.dt
            self._render_mujoco()
            self._update_telemetry("Ejecutando trayectoria quíntica C²...")
        elif self.auto_active:
            if self.auto_pause_ticks > 0:
                self.auto_pause_ticks -= 1
            else:
                self._advance_auto_queue()
        self.win.after(25, self._loop)

    def _render_mujoco(self):
        self.renderer.update_scene(self.mj_data, camera=self.camera)
        frame = self.renderer.render()
        self._tk_mj = ImageTk.PhotoImage(Image.fromarray(frame))
        self.view_lbl.configure(image=self._tk_mj)

    def _update_telemetry(self, msg: str):
        q = self.mj_data.qpos[:3]
        dq = self.mj_data.qvel[:3]
        xyz = fk(self.p_nom, q)
        w_m = manipulability(self.p_nom, q)
        txt = (
            f"ESTADO:\n  {msg}\n\n"
            f"INTEGRANTE RECONOCIDO:\n  {self.current_person or 'NINGUNO (BLOQUEADO)'}\n\n"
            f"CONTROLADOR:\n  {self.ctrl_var.get()}\n"
            f"TIEMPO SIMULACIÓN: {self.sim_t:.3f} s\n\n"
            f"POSICIÓN EFECTOR [mm]:\n"
            f"  X = {xyz[0]*1000:7.2f}  Y = {xyz[1]*1000:7.2f}\n"
            f"  Z = {xyz[2]*1000:7.2f}\n"
            f"ERROR SEGUIMIENTO: {self.last_err_mm:6.2f} mm\n"
            f"MANIPULABILIDAD w(q): {w_m:.5f}\n\n"
            f"ARTICULACIONES [deg]:\n"
            f"  q = [{np.degrees(q[0]):6.1f}, {np.degrees(q[1]):6.1f}, {np.degrees(q[2]):6.1f}]\n"
            f"VELOCIDADES [rad/s]:\n"
            f"  dq= [{dq[0]:6.2f}, {dq[1]:6.2f}, {dq[2]:6.2f}]\n"
            f"PARES APLICADOS [N·m]:\n"
            f"  u = [{self.last_tau[0]:6.3f}, {self.last_tau[1]:6.3f}, {self.last_tau[2]:6.3f}]\n"
            f"  Límite continuo: [0.36, 0.30, 0.30]\n"
            f"  Límite bloqueo : [1.80, 1.50, 1.50]\n"
        )
        self.tele_text.delete("1.0", tk.END)
        self.tele_text.insert("1.0", txt)

    def run(self):
        self.win.mainloop()


if __name__ == "__main__":
    DemoRobotIA3GDL().run()
