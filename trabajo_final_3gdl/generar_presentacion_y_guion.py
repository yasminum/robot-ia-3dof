# -*- coding: utf-8 -*-
"""
Generador de Presentación Ejecutiva 16:9 (.pptx) + Notas del Orador
Trabajo Final MIA-401 — Grupo 2 (UNI FIIS)
Consistente 100% con el Informe Final Integral (37 págs., 118/118 pruebas).
"""

import pathlib
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = pathlib.Path(r"C:\Users\yurrego\OneDrive - EFICITEC S.A.C\Documentos\ROBOTICA Y SISTEMAS AUTONOMOS\TRABAJO_FINAL_ROBOTICA_3GDL_SUPERIOR")
FIGS = ROOT / "results" / "figuras"
OUT_PPTX = ROOT / "Presentacion_Final_Robotica_3GDL_Grupo2_UNI.pptx"

# Paleta ejecutiva UNI FIIS
NAVY    = RGBColor(0x15, 0x32, 0x4D)
CRIMSON = RGBColor(0x8B, 0x1A, 0x1A)
TEAL    = RGBColor(0x0E, 0x74, 0x90)
EMERALD = RGBColor(0x15, 0x80, 0x3D)
AMBER   = RGBColor(0xB4, 0x53, 0x09)
PURPLE  = RGBColor(0x5B, 0x21, 0xB6)
BG      = RGBColor(0xF8, 0xFA, 0xFC)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BD = RGBColor(0xD6, 0xE0, 0xEB)
TEXT    = RGBColor(0x1E, 0x29, 0x3B)
MUTED   = RGBColor(0x47, 0x55, 0x69)
SOFT_BL = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_GR = RGBColor(0xF0, 0xFD, 0xF4)
SOFT_RD = RGBColor(0xFE, 0xF2, 0xF2)
SOFT_AM = RGBColor(0xFF, 0xFB, 0xEB)
LIGHT_ROW = RGBColor(0xF1, 0xF5, 0xF9)

FONT = "Calibri"

SPEAKER_COLOR = {
    "AMIT":      NAVY,
    "FRANKLIN":  TEAL,
    "JOSÉ LUIS": CRIMSON,
    "RAQUEL":    PURPLE,
    "YASMÍN":    EMERALD,
}

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

TOTAL_SLIDES = 16


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text):
    ns = slide.notes_slide
    tf = ns.notes_text_frame
    tf.text = text.strip()


def add_rect(slide, x, y, w, h, fill_rgb, border_rgb=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    if border_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = border_rgb
        sh.line.width = Pt(border_pt)
    if rounded:
        try:
            sh.adjustments[0] = 0.08
        except Exception:
            pass
    return sh


def add_textbox(slide, x, y, w, h, text, size=14, bold=False, italic=False,
                color=TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=13, color=TEXT, space_after=5):
    """items: list of (bold_prefix, rest_text) or plain str"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, it in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.12
        if isinstance(it, tuple):
            prefix, body = it
            r0 = p.add_run()
            r0.text = "▸ "
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = CRIMSON
            r1 = p.add_run()
            r1.text = prefix
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
        else:
            r0 = p.add_run()
            r0.text = "▸ " + it
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.color.rgb = color
    return tb


def add_card(slide, x, y, w, h, title, bullets, accent=NAVY, fill=WHITE, title_size=14, body_size=12.5, space_after=4):
    add_rect(slide, x, y, w, h, fill, CARD_BD, 1.0, rounded=True)
    add_rect(slide, x, y, w, 0.08, accent, None, 0, rounded=False)
    add_textbox(slide, x + 0.12, y + 0.12, w - 0.24, 0.34, title,
                size=title_size, bold=True, color=accent)
    add_bullets(slide, x + 0.10, y + 0.44, w - 0.20, h - 0.50, bullets,
                size=body_size, color=TEXT, space_after=space_after)


def add_kpi(slide, x, y, w, h, value, label, sub="", accent=NAVY, fill=WHITE):
    add_rect(slide, x, y, w, h, fill, CARD_BD, 1.0, rounded=True)
    add_rect(slide, x, y, 0.08, h, accent, None, 0, rounded=False)
    add_textbox(slide, x + 0.14, y + 0.08, w - 0.20, 0.42, value,
                size=21, bold=True, color=accent)
    add_textbox(slide, x + 0.14, y + 0.48, w - 0.20, 0.28, label,
                size=11.5, bold=True, color=TEXT)
    if sub:
        add_textbox(slide, x + 0.14, y + 0.74, w - 0.20, h - 0.80, sub,
                    size=10.5, color=MUTED)


def add_image_fit(slide, img_name, x, y, w, h, caption=None):
    """Dibuja un marco limpio e inserta la imagen preservando su relación de aspecto exacta."""
    add_rect(slide, x, y, w, h, WHITE, CARD_BD, 1.0, rounded=True)
    cap_h = 0.28 if caption else 0.04
    pad = 0.07
    inner_w = w - 2 * pad
    inner_h = h - 2 * pad - cap_h
    p = FIGS / img_name
    with Image.open(p) as im:
        iw, ih = im.size
    scale = min(inner_w / iw, inner_h / ih)
    disp_w = iw * scale
    disp_h = ih * scale
    cx = x + pad + (inner_w - disp_w) / 2.0
    cy = y + pad + (inner_h - disp_h) / 2.0
    slide.shapes.add_picture(str(p), Inches(cx), Inches(cy), Inches(disp_w), Inches(disp_h))
    if caption:
        add_textbox(slide, x + 0.10, y + h - cap_h - 0.02, w - 0.20, cap_h,
                    caption, size=9.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=11, highlight_rows=None):
    highlight_rows = set(highlight_rows or [])
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for j, head in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = head
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        is_hl = i in highlight_rows
        bg_c = SOFT_GR if is_hl else (LIGHT_ROW if i % 2 == 1 else WHITE)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (j == 0)
            r.font.color.rgb = EMERALD if (is_hl and j == 0) else TEXT
    return tbl


def new_slide(slide_num, title, speaker, topic_tag):
    slide = prs.slides.add_slide(BLANK)
    set_bg(slide, BG)
    # Header
    add_rect(slide, 0, 0, 13.333, 0.84, NAVY)
    add_rect(slide, 0, 0.84, 13.333, 0.06, CRIMSON)
    add_textbox(slide, 0.42, 0.14, 9.15, 0.56, title,
                size=21, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
    # Speaker + Topic Pill
    pill_color = SPEAKER_COLOR.get(speaker, CRIMSON)
    add_rect(slide, 9.68, 0.17, 3.25, 0.50, pill_color, WHITE, 1.0, rounded=True)
    add_textbox(slide, 9.72, 0.18, 3.17, 0.48, f"{speaker}  ·  {topic_tag}",
                size=11.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    # Footer
    add_rect(slide, 0.42, 7.04, 12.49, 0.015, CARD_BD)
    add_textbox(slide, 0.42, 7.08, 9.5, 0.30,
                "UNI FIIS · Maestría en Inteligencia Artificial (MIA-401) · Trabajo Final Grupo 2 — Brazo Robótico 3 GDL + IA",
                size=9.5, color=MUTED)
    add_textbox(slide, 11.4, 7.08, 1.50, 0.30, f"{slide_num} / {TOTAL_SLIDES}",
                size=10, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)
    return slide


# ==============================================================================
# SLIDE 1 — PORTADA FORMAL UNI FIIS
# ==============================================================================
s1 = prs.slides.add_slide(BLANK)
set_bg(s1, NAVY)
add_rect(s1, 0, 0, 0.28, 7.5, CRIMSON)
add_rect(s1, 0.28, 6.62, 13.053, 0.88, RGBColor(0x0D, 0x22, 0x36))

# Logo UNI en tarjeta blanca limpia
add_rect(s1, 0.70, 0.55, 1.38, 1.65, WHITE, None, 0, rounded=True)
s1.shapes.add_picture(str(FIGS / "logo_uni.png"), Inches(0.84), Inches(0.66), Inches(1.10), Inches(1.42))

add_textbox(s1, 2.30, 0.62, 10.4, 0.42, "UNIVERSIDAD NACIONAL DE INGENIERÍA — FIIS",
            size=16, bold=True, color=RGBColor(0xF8, 0xB4, 0xB4))
add_textbox(s1, 2.30, 1.02, 10.4, 0.38, "Maestría en Inteligencia Artificial · Robótica y Sistemas Autónomos (MIA-401)",
            size=14, color=RGBColor(0xCB, 0xD5, 0xE1))
add_textbox(s1, 2.30, 1.44, 10.4, 0.36, "TRABAJO FINAL — GRUPO 2",
            size=13, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

# Título principal
add_textbox(s1, 0.70, 2.42, 12.1, 1.48,
            "Brazo Robótico de 3 GDL con Reconocimiento Facial,\nLógica Difusa Mamdani, Control Robusto y Soft Sensor DBP",
            size=29, bold=True, color=WHITE)
add_textbox(s1, 0.70, 3.88, 12.1, 0.55,
            "Integración completa en MATLAB Online / Simulink (sin toolboxes pagos) y verificación cruzada en MuJoCo 3.17",
            size=15, italic=True, color=RGBColor(0xE2, 0xE8, 0xF0))

# 5 tarjetas de integrantes (reparto visible desde la portada)
team = [
    ("1. Amit Flores", "Problema y Cinemática DH", NAVY),
    ("2. Franklin Alegría", "Dinámica y Lyapunov", TEAL),
    ("3. José Luis Espinoza", "10 Controladores y NSGA-II", CRIMSON),
    ("4. Raquel Medianero", "MLP Facial y DBP", PURPLE),
    ("5. Yasmín Urrego", "Demo Simulink y Cierre", EMERALD),
]
for idx, (nom, rol, col) in enumerate(team):
    cx = 0.70 + idx * 2.45
    add_rect(s1, cx, 4.72, 2.30, 1.42, WHITE, None, 0, rounded=True)
    add_rect(s1, cx, 4.72, 2.30, 0.14, col)
    add_textbox(s1, cx + 0.10, 4.94, 2.10, 0.45, nom, size=12.5, bold=True, color=NAVY)
    add_textbox(s1, cx + 0.10, 5.40, 2.10, 0.56, rol, size=11, color=MUTED)

# Franja inferior
add_textbox(s1, 0.70, 6.78, 7.2, 0.45,
            "Docente: Mg. Wilson Dennis Reyes Vásquez  ·  Sección B  ·  2026-2",
            size=13, bold=True, color=WHITE)
add_rect(s1, 8.20, 6.78, 4.65, 0.46, EMERALD, None, 0, rounded=True)
add_textbox(s1, 8.25, 6.80, 4.55, 0.42, "100% Simulación Verificada  ·  118/118 Pruebas PASS",
            size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

add_notes(s1, """
AMIT (Apertura — 20 segundos):
Buenos días/noches, profesor y compañeros. Somos el Grupo 2 y presentamos nuestro proyecto final: un brazo robótico de 3 grados de libertad que integra reconocimiento facial, lógica difusa Mamdani, control robusto y una red neuronal dinámica Soft Sensor, todo validado en simulación con MATLAB/Simulink y MuJoCo.
Vamos a exponer los 5 integrantes en orden: primero yo veré el problema y la cinemática; Franklin la dinámica y Lyapunov; José Luis los 10 controladores y NSGA-II; Raquel la visión facial y la red dinámica DBP; y Yasmín hará la demostración en vivo en Simulink con las limitaciones y conclusiones.
""")


# ==============================================================================
# SLIDE 2 — AMIT: PLANTEAMIENTO DEL PROBLEMA Y ARQUITECTURA EN 4 PASOS
# ==============================================================================
s2 = new_slide(2, "Planteamiento del Problema y Flujo del Sistema en 4 Pasos", "AMIT", "Problema y Flujo")

# 4 pasos sencillos arriba
steps = [
    ("1. PERCEPCIÓN", "Rostro (5 integrantes)\nMLP + Filtro Difuso\nDa visto bueno o bloquea", PURPLE),
    ("2. TAREA 3 PUNTOS", "Punto A (Home)\n→ Punto B (Pick)\n→ Punto C (Estación)", NAVY),
    ("3. CONTROL SIMULINK", "PID No Lineal (ganancias\nsustentadas) + 10 leyes\n+ Cinemática Directa XYZ", CRIMSON),
    ("4. DIFUSO + DBP", "Soft Sensor DBP 100 Hz\n+ Robot Móvil Difuso 7×7\n(estaciona 8/8 peores)", TEAL),
]
for i, (st_t, st_b, col) in enumerate(steps):
    sx = 0.42 + i * 3.16
    add_rect(s2, sx, 1.06, 2.94, 1.38, WHITE, col, 1.5, rounded=True)
    add_rect(s2, sx, 1.06, 2.94, 0.34, col)
    add_textbox(s2, sx + 0.08, 1.08, 2.78, 0.30, st_t, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s2, sx + 0.10, 1.46, 2.74, 0.90, st_b, size=11.5, color=TEXT, align=PP_ALIGN.CENTER)
    if i < 3:
        add_textbox(s2, sx + 2.93, 1.52, 0.25, 0.40, "➜", size=16, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)

# KPIs de metas del diseño (izquierda) + Figura 10 (derecha)
add_kpi(s2, 0.42, 2.62, 3.65, 1.18, "≤ 5.0 mm  y  ≤ 2.0 s", "Meta de precisión con 150 g",
        "Trayectoria quíntica C² (1.60 s) sin saturación", accent=NAVY, fill=SOFT_BL)
add_kpi(s2, 0.42, 3.94, 3.65, 1.18, "AX-18A / AX-12A", "Planta 3 GDL (Conejo Benítez 2021)",
        "τ_max = [1.8, 1.5, 1.5] N·m · τ_cont = 0.30 N·m", accent=CRIMSON, fill=SOFT_RD)
add_kpi(s2, 0.42, 5.26, 3.65, 1.62, "Solo Simulación", "Alcance claro y honesto",
        "Sin hardware físico. El rostro actúa como disparador de estación (no reemplaza seguridad ISO 10218).",
        accent=AMBER, fill=SOFT_AM)

add_image_fit(s2, "fig10_arquitectura_y_maquina_estados.png", 4.25, 2.62, 8.66, 4.26,
              "Arquitectura multimodo y máquina de estados: percepción facial → supervisor → control → planta 3 GDL")

add_notes(s2, """
AMIT (Diapositiva 2 — 1 minuto):
El problema integra dos tareas del curso: primero, nuestro brazo de 3 GDL recibe el visto bueno al reconocer el rostro de cualquiera de los 5 integrantes, y ejecuta un recorrido de 3 puntos: Punto A en Home, Punto B de recogida y Punto C en la estación destino (quedando bloqueado en Home ante desconocidos). Todo el PID no lineal corre en Simulink con ganancias sustentadas matemáticamente y un bloque MATLAB Function de Cinemática Directa que grafica X, Y, Z.
Segundo, completamos y validamos la tabla de inferencia difusa 7x7 del robot móvil para que estacione correctamente incluso en los peores casos. Todo se valida estrictamente en simulación de software, sin hardware físico ni enclavamiento ISO 10218.
""")


# ==============================================================================
# SLIDE 3 — AMIT: MODELADO CINEMÁTICO (DH, IK, YOSHIKAWA Y REFERENCIAS)
# ==============================================================================
s3 = new_slide(3, "Modelado Cinemático: Denavit-Hartenberg, Inversa y Singularidades", "AMIT", "Cinemática DH")

# Tabla DH arriba izquierda
add_textbox(s3, 0.42, 1.00, 5.9, 0.30, "Tabla Denavit-Hartenberg Estándar (función DHL del curso)",
            size=13, bold=True, color=NAVY)
add_table(s3, 0.42, 1.32, 5.95, 1.56,
          ["Articulación", "θᵢ", "dᵢ [m]", "aᵢ [m]", "αᵢ [rad]"],
          [
              ["1. Cintura (AX-18A)", "q₁", "0.079", "0", "π/2"],
              ["2. Hombro (AX-12A)", "q₂", "0", "0.113", "0"],
              ["3. Codo (AX-12A)", "q₃", "0", "0.140", "0"],
          ],
          col_widths=[2.15, 0.75, 1.00, 1.00, 1.05], font_size=11)

# Tarjeta cinemática inversa + Jacobiano (arriba derecha)
add_card(s3, 6.55, 0.98, 6.36, 1.94,
         "Cinemática Inversa, Jacobiano 3×3 y Trayectoria Quíntica",
         [
             ("Inversa analítica cerrada: ", "rama codo arriba (q₃ < 0) en las 5 estaciones para evitar el cruce de singularidad."),
             ("Jacobiano posicional J ∈ ℝ³ˣ³: ", "det(J) = −l₁ l₂ sin(q₃) · r; singularidad solo en codo extendido (q₃=0) o sobre eje z (r=0)."),
             ("4 perfiles (50 g): ", "Escalón satura 10.2% (1.80 N·m); la Quíntica C² logra 0.0% sat. y entrada ≤5 mm en 1.47 s."),
         ],
         accent=NAVY, fill=WHITE, title_size=13, body_size=11.2, space_after=2.5)

# Figura 9 completa abajo (ratio 2.58 -> encaja perfecto en 12.49 x 3.85!)
add_image_fit(s3, "fig9_espacio_trabajo_y_referencias.png", 0.42, 3.04, 12.49, 3.86,
              "(a) Manipulabilidad de Yoshikawa w(q) = |det J|: las 5 estaciones están al 90.7%–94.0% del óptimo;  (b) Esfuerzo pico en 4 perfiles de referencia")

add_notes(s3, """
AMIT (Diapositiva 3 — 1 minuto 15 segundos):
Para el modelado cinemático aplicamos exactamente la convención Denavit-Hartenberg del curso mediante la función DHL: altura de base 79 mm, eslabón 1 de 113 mm y eslabón 2 de 140 mm, tomados de Conejo Benítez (2021).
La cinemática inversa es analítica y exacta; elegimos siempre la configuración codo arriba (q3 negativo) para no cruzar la singularidad de codo.
Un detalle importante: como es un posicionador 3D, usamos el Jacobiano lineal posicional de 3 por 3. Su determinante se anula solo cuando el codo está estirado o sobre el eje vertical. En la gráfica izquierda de Yoshikawa vemos que Home, el punto de recogida B y las 5 estaciones del grupo están en la zona amarilla de alta manipulabilidad, entre 80 y 94% del máximo.
Finalmente, comparamos 4 perfiles de trayectoria: el escalón satura los motores 10.2%, mientras que el interpolador quíntico C2 elimina la saturación por completo y llega en 1.47 segundos. Ahora le doy pase a Franklin para la dinámica y estabilidad.
""")


# ==============================================================================
# SLIDE 4 — FRANKLIN: MODELO DINÁMICO EULER-LAGRANGE Y VERIFICACIÓN MUJOCO
# ==============================================================================
s4 = new_slide(4, "Modelo Dinámico (Euler-Lagrange) y Verificación Cruzada MuJoCo", "FRANKLIN", "Dinámica y MuJoCo")

# Ecuación y masas a la izquierda
add_card(s4, 0.42, 1.04, 6.25, 2.52,
         "Dinámica Euler-Lagrange (Conejo Benítez, 2021)",
         [
             ("Ecuación acoplada: ", "M(q) q̈ + C(q, q̇) q̇ + g(q) + Fᵥ q̇ = τ + d(t)."),
             ("Masas exactas (Tabla 3.7): ", "m₁ = 0.147 kg (eje z), m₂ = 0.116 kg (codo), m₃ = 0.080 kg (efector); I₁ = 2.0×10⁻⁴ kg·m², I₂ = I₃ = 0 (masas puntuales; Steiner domina >50×)."),
             ("Propiedad de pasividad: ", "Ṁ(q) − 2C(q, q̇) es antisimétrica con error < 10⁻⁷."),
             ("Alcance honesto: ", "MuJoCo 3.17 (CRBA/RNE en 30 estados) verifica consistencia algebraica del software, no valida hardware físico."),
         ],
         accent=TEAL, fill=WHITE, title_size=13.5, body_size=12)

# 3 KPIs de verificación a la derecha
add_kpi(s4, 6.86, 1.04, 2.95, 1.18, "9.02×10⁻¹⁷ m", "Error Posición FK",
        "DH analítico vs. MuJoCo (precisión de máquina)", accent=TEAL, fill=SOFT_BL)
add_kpi(s4, 9.96, 1.04, 2.95, 1.18, "2.07×10⁻⁹ kg·m²", "Error Inercia M(q)",
        "Lagrange vs. mj_fullM en 30 poses aleatorias", accent=NAVY, fill=WHITE)
add_kpi(s4, 6.86, 2.36, 2.95, 1.20, "2.45×10⁻⁹ N·m", "Error Coriolis + g(q)",
        "C(q,q̇)q̇ + g(q) vs. qfrc_bias de MuJoCo", accent=EMERALD, fill=SOFT_GR)
add_kpi(s4, 9.96, 2.36, 2.95, 1.20, "0 Discrepancia", "Mismos parámetros",
        "Mismo modelo en Python, MATLAB/Simulink y XML", accent=CRIMSON, fill=SOFT_RD)

# Figura 8 abajo full-width (ratio 3.10 -> encaja perfecto en 12.49 x 3.22!)
add_image_fit(s4, "fig8_gemelo_mujoco_3d.png", 0.42, 3.70, 12.49, 3.22,
              "Modelo digital de simulación 3D en MuJoCo (brazo_3d_exacto.xml) con las 5 estaciones del equipo (estrictamente simulación de software)")

add_notes(s4, """
FRANKLIN (Diapositiva 4 — 1 minuto 10 segundos):
A partir de la tabla Denavit-Hartenberg derivamos el modelo dinámico completo usando Euler-Lagrange: matriz de inercia M(q), matriz de Coriolis C por símbolos de Christoffel, vector gravitatorio g(q) y fricción viscosa Fv.
Corregimos las masas tomando exactamente la Tabla 3.7 de Conejo Benítez: 0.147 kg en la base, 0.116 en el codo y 0.080 en el efector, con inercia de rotor I1 igual a 2 por 10 a la menos 4.
Para asegurar que nuestras ecuaciones no tenían ningún error de signo o de álgebra, las comparamos punto a punto en 30 estados aleatorios contra el motor físico MuJoCo 3.17. Obtuvimos diferencias de 10 a la menos 17 metros en posición y 10 a la menos 9 en inercia y gravedad. Esto demuestra consistencia exacta de software entre Python, MATLAB y MuJoCo, aclarando siempre que no reemplaza una prueba en hardware físico.
""")


# ==============================================================================
# SLIDE 5 — FRANKLIN: CERTIFICADO DE LYAPUNOV Y ROBUSTEZ
# ==============================================================================
s5 = new_slide(5, "Estabilidad de Lyapunov y Barridos de Incertidumbre", "FRANKLIN", "Lyapunov")

# Tabla de certificación Lyapunov (izquierda)
add_textbox(s5, 0.42, 1.00, 6.5, 0.30, "PID No Lineal Certificado sin depender de Fv (Kp = 22.0, Ki = 1.8, Kv = 0.28)",
            size=13, bold=True, color=TEAL)
add_table(s5, 0.42, 1.32, 6.75, 1.56,
          ["Carga", "Kg", "M_min", "M_max", "Kv,min", "Kv", "Margen"],
          [
              ["0 g",   "0.981", "0.00020", "0.00788", "0.0266", "0.28", "10.54×  Sí"],
              ["50 g",  "1.354", "0.00020", "0.01204", "0.0632", "0.28", "4.43×  Sí"],
              ["150 g", "2.098", "0.00020", "0.02038", "0.1879", "0.28", "1.49×  Sí"],
          ],
          col_widths=[0.80, 0.85, 0.95, 0.95, 0.90, 0.80, 1.50], font_size=11, highlight_rows=[2])

# Tarjeta hallazgos clave (derecha)
add_card(s5, 7.35, 0.98, 5.56, 1.94,
         "Claves de Estabilidad y Pasividad",
         [
             ("Teorema Kelly-Santibáñez: ", "Kp > Kg y Kv > M_max² Ki / [(Kp−Kg) M_min], válido en dominio no saturado sin depender de Fv."),
             ("Saturación honesta: ", "0.0% sat. en 7/8 esc. (incl. 150 g); en E3 (0.25 Fv) hay 13.55% sat. transitoria (converge a 0.13 mm)."),
             ("Hallazgo crítico: ", "usar feedforward Fv·q̇d (velocidad deseada) evita amortiguamiento negativo cuando Fv cae al 25%."),
         ],
         accent=TEAL, fill=WHITE, title_size=13, body_size=11.0, space_after=2.5)

# Figura 7 abajo (ratio 2.62 -> 12.49 x 3.88!)
add_image_fit(s5, "fig7_lyapunov_y_robustez_12.png", 0.42, 3.04, 12.49, 3.86,
              "(a) Cota analítica de Lyapunov sin fricción hasta 150 g (margen 1.49×);  (b) Aprobación de los 10 controladores en 12 barridos masa × fricción")

add_notes(s5, """
FRANKLIN (Diapositiva 5 — 1 minuto 15 segundos):
Aplicando el teorema de estabilidad de Kelly-Santibáñez, diseñamos el PID no lineal con Kp igual a 22, Ki igual a 1.8 y Kv igual a 0.28.
Como se ve en la tabla, incluso con la carga máxima de 150 gramos, nuestro Kv de 0.28 supera el mínimo requerido de 0.1879 con un margen de 1.49 veces, sin necesidad de depender de la fricción viscosa Fv dentro del dominio no saturado.
Además, descubrimos un punto técnico muy importante: si un controlador por par calculado cancela el 100% de la fricción medida y en la práctica la fricción cae al 25%, el robot se vuelve inestable. Cambiando esa compensación a la velocidad deseada q_dot_d mantuvimos la pasividad.
En la gráfica derecha se ve la malla de 12 barridos de masa por fricción: solo 3 arquitecturas logran 12 de 12 aprobados, que ahora explicará en detalle José Luis.
""")


# ==============================================================================
# SLIDE 6 — JOSÉ LUIS: COMPARATIVA DE 10 CONTROLADORES EN 8 ESCENARIOS
# ==============================================================================
s6 = new_slide(6, "Comparativa de 10 Controladores: Jerarquía Honesta (8/8 y 12/12)", "JOSÉ LUIS", "10 Controladores")

# Figura 5 arriba (ratio 2.13 -> 12.49 x 4.02!)
add_image_fit(s6, "fig5_matriz_8_escenarios_10_controladores.png", 0.42, 1.00, 12.49, 3.92,
              "Matriz de cumplimiento (error ≤ 5 mm y t_s ≤ 2.0 s) en 3 escenarios de diseño (E1–E3) y 5 fuera de muestra OOS (E4–E8)")

# 3 tarjetas de ganadores complementarios abajo
add_card(s6, 0.42, 5.04, 4.02, 1.88,
         "#8 CTC + Neuro-RBF (Adaptativo)",
         [
             ("Líder en precisión pura: ", "0.02 mm en 150 g (RMS 0.412°), 0.0% saturación en los 20 casos."),
             ("Sin entrenamiento offline: ", "pesos inician en W=0 con e-modification (κ=0.05); ‖W‖_F ≤ 0.29 en 15 s."),
         ],
         accent=EMERALD, fill=SOFT_GR, title_size=13, body_size=11.5)

add_card(s6, 4.66, 5.04, 4.02, 1.88,
         "#10 CTC-PID NSGA-II (Fijo Offline)",
         [
             ("Líder en ganancias fijas: ", "0.62 mm (RMS 0.478°), 0.0% saturación en los 20 casos."),
             ("Garantías formales: ", "polos ZOH ρ ≤ 0.9936 estables en ±40% inercia y mejor D_max = 28.0%."),
         ],
         accent=CRIMSON, fill=SOFT_RD, title_size=13, body_size=11.5)

add_card(s6, 8.90, 5.04, 4.01, 1.88,
         "#2 PID No Lineal Lyapunov",
         [
             ("Líder sin modelo M(q): ", "3.36 mm en 150 g (8/8 y 12/12) usando solo g(q)."),
             ("Mejora Difusa Mamdani: ", "sintonización adaptativa en Simulink baja error a 3.04 mm (8/8 y 12/12)."),
         ],
         accent=NAVY, fill=SOFT_BL, title_size=13, body_size=11.5)

add_notes(s6, """
JOSÉ LUIS (Diapositiva 6 — 1 minuto):
Implementamos y probamos 10 leyes de control distintas bajo las mismas condiciones: 3 escenarios de diseño (nominal, 150 gramos y baja fricción) más 5 escenarios fuera de muestra con fricción seca, ruido, pulso externo y perturbación combinada.
No declaramos un ganador único, sino una jerarquía honesta de las 3 arquitecturas que aprueban 8 de 8 escenarios y 12 de 12 barridos:
Primero, el número 8, CTC con neuro-precompensación RBF, lidera en precisión con 0.02 milímetros y 0% de saturación; sus pesos parten en cero y se acotan en línea con e-modification.
Segundo, el número 10, CTC-PID optimizado con NSGA-II, lidera en ganancias fijas offline con 0.62 milímetros, 0% de saturación y estabilidad discreta certificada.
Y tercero, el PID no lineal de Lyapunov cumple 8 de 8 sin necesitar la matriz de inercia M(q), logrando 3.36 milímetros —y 3.04 milímetros en su versión difusa Mamdani.
""")


# ==============================================================================
# SLIDE 7 — JOSÉ LUIS: NSGA-II MULTI-SEMILLA Y ESTABILIDAD DISCRETA ZOH
# ==============================================================================
s7 = new_slide(7, "Optimización NSGA-II (5 Semillas) y Estabilidad Discreta ZOH", "JOSÉ LUIS", "NSGA-II y ZOH")

# Figura 4 arriba (ratio 2.61 -> 12.49 x 3.65!)
add_image_fit(s7, "fig4_nsga2_pareto_multiseed.png", 0.42, 1.00, 12.49, 3.55,
              "Frentes de Pareto de 5 semillas independientes (101–105, 1200 evaluaciones totales) y convergencia repetible de f₁")

# 3 KPIs + Tabla ZOH abajo
add_kpi(s7, 0.42, 4.70, 2.75, 1.05, "1200 evals", "5 semillas × 16 × 15",
        "HV = 0.608 ± 0.076 · Spacing = 0.0027", accent=CRIMSON, fill=SOFT_RD)
add_kpi(s7, 0.42, 5.86, 2.75, 1.05, "±40% Inercia", "Robustez ZOH (200 Hz)",
        "Polos rápidos ρ_PD ≤ 0.875 (< 1)", accent=EMERALD, fill=SOFT_GR)

add_textbox(s7, 3.35, 4.66, 9.55, 0.28, "Verificación Dimensional y Polos Discretos ZOH Exactos (T = 0.005 s) — CTC-PID NSGA-II (Semilla 101)",
            size=12, bold=True, color=NAVY)
add_table(s7, 3.35, 4.96, 9.56, 1.95,
          ["Eje", "Kp [s⁻²]", "Ki [s⁻³]", "Kv [s⁻¹]", "Mᵢᵢ·Kp [N·m/rad]", "Kv·T", "Kp·T²", "Ki·T³", "ρ_ZOH"],
          [
              ["1 (Base)",   "2557.5", "3389.2", "106.1", "13.67", "0.530", "0.064", "0.00042", "0.9930"],
              ["2 (Hombro)", "2895.4", "5520.9", "94.2",  "17.15", "0.471", "0.072", "0.00069", "0.9898"],
              ["3 (Codo)",   "3200.0", "3950.7", "79.6",  "5.02",  "0.398", "0.080", "0.00049", "0.9936"],
          ],
          col_widths=[1.40, 1.00, 1.00, 0.95, 1.56, 0.85, 0.90, 0.95, 0.95], font_size=10.5, highlight_rows=[2])

add_notes(s7, """
JOSÉ LUIS (Diapositiva 7 — 50 segundos):
Para el controlador 10 usamos el algoritmo evolutivo multiobjetivo NSGA-II en 5 corridas independientes —1200 evaluaciones en total— minimizando simultáneamente el error medio f1 y el esfuerzo térmico medio f2 sobre los tres escenarios de diseño.
Un punto clave que verificamos: aunque Kp vale 3200 en aceleración, al multiplicarlo por la inercia del codo M33 el par equivalente es solo 5.02 N·m por radián, por eso nunca satura.
Además, revisamos la estabilidad discreta exacta a 200 Hz con retención de orden cero ZOH: todos los polos quedan dentro del círculo unitario con radio espectral menor o igual a 0.9936, y el sistema sigue estable incluso si la inercia real varía entre -40% y +150%.
""")


# ==============================================================================
# SLIDE 8 — JOSÉ LUIS: RESPUESTA CON CARGA 150 g Y RESTRICCIÓN TÉRMICA
# ==============================================================================
s8 = new_slide(8, "Desempeño con Carga Máxima (150 g) y Restricción Térmica", "JOSÉ LUIS", "Carga y Térmico")

# Figura 6 arriba (ratio 2.68 -> 12.49 x 3.90!)
add_image_fit(s8, "fig6_trayectorias_y_pares_150g.png", 0.42, 1.00, 12.49, 3.88,
              "Error cartesiano y par de hombro |τ₂(t)| bajo 150 g frente al límite continuo térmico (0.30 N·m) y de bloqueo (1.50 N·m)")

# 3 tarjetas explicativas abajo
add_card(s8, 0.42, 5.02, 4.02, 1.90,
         "Precisión y Cero Bloqueo",
         [
             ("Entrada permanente ≤ 5 mm: ", "en 1.45–1.49 s (meta ≤ 2.0 s)."),
             ("Saturación de bloqueo (1.50 N·m): ", "0.0% en #8, #10 y #2 bajo 150 g."),
         ],
         accent=NAVY, fill=WHITE, title_size=13, body_size=12)

add_card(s8, 4.66, 5.02, 4.02, 1.90,
         "Realidad Física del AX-12A",
         [
             ("Par gravitatorio mínimo (150 g): ", "0.70 N·m > 0.30 N·m (límite continuo del servo)."),
             ("Conclusión honesta: ", "ningún controlador puede operar al 100% continuo con 150 g sin sobrecalentar."),
         ],
         accent=AMBER, fill=SOFT_AM, title_size=13, body_size=12)

add_card(s8, 8.90, 5.02, 4.01, 1.90,
         "Ciclo de Trabajo Admisible D_max",
         [
             ("Fórmula térmica Joule: ", "D_max = (τ_cont / τ_RMS)² × 100%."),
             ("Operación segura: ", "D_max = 28.0% (#10) → 1 maniobra de 1.95 s cada ≥ 7.0 s (29.6% en modo Cautela)."),
         ],
         accent=CRIMSON, fill=SOFT_RD, title_size=13, body_size=12)

add_notes(s8, """
JOSÉ LUIS (Diapositiva 8 — 45 segundos):
Aquí observamos la respuesta real en el tiempo con la carga máxima de 150 gramos. A la izquierda, las tres leyes ganadoras entran a la banda de 5 milímetros antes de 1.5 segundos sin rebasar nunca el límite de bloqueo de 1.5 N·m.
A la derecha destacamos un análisis térmico honesto: sostener 150 gramos en el hombro requiere al menos 0.70 N·m contra gravedad, que ya es mayor al límite continuo de 0.30 N·m del servomotor AX-12A. Por eso calculamos el ciclo de trabajo admisible D_max igual a 28%, es decir, una maniobra de 2 segundos cada 7 segundos para proteger el motor. Ahora Raquel presentará los módulos de inteligencia artificial.
""")


# ==============================================================================
# SLIDE 9 — RAQUEL: DATASET FACIAL LIMPIO Y 7 PRÁCTICAS ANTI-SOBREAJUSTE
# ==============================================================================
s9 = new_slide(9, "Reconocimiento Facial: Dataset Deduplicado y 7 Prácticas", "RAQUEL", "Dataset y MLP")

# Figura 1 a la izquierda (ratio 1.91 -> 7.60 x 4.08) + KPIs debajo
add_image_fit(s9, "fig1_dataset_balanceado_50.png", 0.42, 1.00, 7.65, 4.35,
              "50 fotos únicas balanceadas 1:1 (verde: 35 entrenamiento · rojo: 15 validación no vista · 7 duplicados eliminados · 0 fuga TIMEBURST)")

# 3 KPIs debajo de la imagen izquierda
add_kpi(s9, 0.42, 5.48, 2.45, 1.42, "33.3% → 3.34%", "Brecha sobreajuste",
        "De modelo ingenuo (41 160 pesos) a MLP (360 pesos)", accent=EMERALD, fill=SOFT_GR)
add_kpi(s9, 3.02, 5.48, 2.45, 1.42, "5 × 10 = 50", "Balance 1:1 exacto",
        "7 dups eliminados + 0 ráfagas repetidas", accent=PURPLE, fill=WHITE)
add_kpi(s9, 5.62, 5.48, 2.45, 1.42, "12/12 Hold-out", "Respaldo exploratorio",
        "4/5 integrantes (Raquel: 0 en hold-out, declarado)", accent=AMBER, fill=SOFT_AM)

# Tarjeta de las 7 prácticas anti-sobreajuste (derecha)
add_card(s9, 8.24, 1.00, 4.67, 5.90,
         "Pipeline + 7 Prácticas Anti-Sobreajuste",
         [
             ("Descriptor transparente: ", "HOG 8×8 + YCbCr + perfil → PCA-24 (ajustado solo en train, 0 fuga PCA) → MLP 25(24+bias)-12-5."),
             ("1. Parada temprana: ", "criterio |J − J_old| < 10⁻⁶ y Early Stopping en validación."),
             ("2. Batch promediado (/nₓ): ", "evita memorizar ruido de fotos sueltas."),
             ("3. Separación estricta: ", "35 train / 15 val no vista + CV 5-Fold + 45 estrés."),
             ("4. Normalización idéntica: ", "entradas en [−1, 1] y salidas One-Hot."),
             ("5. Baja complejidad: ", "solo 12 neuronas ocultas (360 pesos vs. 41 160)."),
             ("6. Bias + Sigmoidea 2: ", "activación centrada en cero (evita saturación)."),
             ("7. Regularización L2: ", "λ = 0.005, η = 0.08 y aumento solo en train."),
         ],
         accent=PURPLE, fill=WHITE, title_size=13.5, body_size=11.5)

add_notes(s9, """
RAQUEL (Diapositiva 9 — 1 minuto):
Para el módulo facial corregimos primero el sobreajuste desde los datos: eliminamos 7 duplicados automáticos y quitamos la ráfaga repetida TIMEBURST, logrando un dataset balanceado de 10 fotos únicas por integrante —35 para entrenar y 15 nunca vistas para validar—, dejando las 12 fotos únicas sobrantes como respaldo exploratorio (declarando honestamente que Raquel tiene cero fotos en ese hold-out).
Luego implementamos exactamente el MLP del curso con las 7 prácticas anti-sobreajuste: parada temprana, entrenamiento por lotes promediado, PCA-24 ajustado estrictamente dentro de cada fold sin fuga de datos, normalización en [-1, 1], reducción de 41 160 pesos a solo 360 pesos, neurona Bias con Sigmoidea 2 y regularización L2. Gracias a esto, la brecha de sobreajuste cayó de 33.3% a solo 3.34%.
""")


# ==============================================================================
# SLIDE 10 — RAQUEL: 6 CASOS, LÍNEAS BASE CLÁSICAS Y SUPERVISOR DIFUSO
# ==============================================================================
s10 = new_slide(10, "MLP Facial: 6 Configuraciones, Clásicos y Rechazo OOD", "RAQUEL", "MLP y Clásicos")

# Figura 2 a la izquierda (ratio 1.45 -> 7.60 x 5.55!)
add_image_fit(s10, "fig2_vision_6casos_antisobreajuste.png", 0.42, 1.00, 7.65, 5.90,
              "(a) 6 casos Activación×Bias;  (b) MLP vs. 4 líneas base CV 5-Fold;  (c) FAR/FRR sobre 200 OOD;  (d) Confusión 5-Fold")

# 3 tarjetas claras a la derecha
add_card(s10, 8.24, 1.00, 4.67, 1.88,
         "6 Configuraciones (Activación × Bias)",
         [
             ("Ganador — Sigmoidea 2 + Bias: ", "Val-15 = 93.33% (14/15), Estrés-45 = 88.89%, menor costo J_val = 0.1506."),
             ("Gaussiana sobreajusta: ", "100% en train pero cae a 53.3% en validación (brecha 46.7%)."),
         ],
         accent=PURPLE, fill=WHITE, title_size=13, body_size=11.5)

add_card(s10, 8.24, 3.00, 4.67, 1.92,
         "Comparación vs. Clásicos (McNemar)",
         [
             ("MLP (CV 5-Fold, 0 fuga): ", "88.00% ± 8.37% (IC95% [76.2%, 94.4%])."),
             ("Supera a k-NN: ", "1-NN (58.0%, p = 0.0007) y 3-NN (62.0%)."),
             ("Sin diferencia vs. lineales: ", "LDA y Logística L2 empatan en 88.0% (p = 1.00) por N=50; conservamos MLP por transparencia en retropropagación."),
         ],
         accent=NAVY, fill=SOFT_BL, title_size=13, body_size=11.5)

add_card(s10, 8.24, 5.04, 4.67, 1.86,
         "Rechazo OOD + Filtro Difuso Mamdani",
         [
             ("200 OOD no-rostro (umbral 0.60): ", "rechazo 91.5% → 94.0% con Difuso (FAR 8.5% → 6.0%)."),
             ("Prueba externa real + #14: ", "rostro no registrado rechazado (c₁=52.5%, u=0.178 → BLOQUEADO en Home) junto a #14."),
         ],
         accent=EMERALD, fill=SOFT_GR, title_size=13, body_size=11.3)

add_notes(s10, """
RAQUEL (Diapositiva 10 — 55 segundos):
Probamos las 6 configuraciones de activación y Bias —tres activaciones con y sin Bias—. La ganadora fue Sigmoidea 2 con Bias, logrando 93.33% en validación no vista y el menor error J_val, mientras que la Gaussiana memorizó el entrenamiento y falló en validación.
Comparamos nuestro MLP contra 4 métodos clásicos usando exactamente los mismos 5 folds: nuestro MLP obtiene 88.0%, supera con significancia estadística a 1-NN y 3-NN, y empata con LDA y Regresión Logística por el tamaño muestral de 50 fotos.
Finalmente, sobre 200 patrones sintéticos no-rostro, el umbral de 0.60 logra 91.5% de rechazo, y el Supervisor Difuso Mamdani baja el error de falsa aceptación de 8.5% a 6.0%. Además, al probar una fotografía real de una persona externa no registrada, el MLP arroja solo 52.5% de confianza y el Supervisor Difuso la bloquea automáticamente en Home (u = 0.178), impidiendo cualquier movimiento no autorizado.
""")


# ==============================================================================
# SLIDE 11 — RAQUEL: RED DINÁMICA RECURRENTE SOFT SENSOR DBP
# ==============================================================================
s11 = new_slide(11, "Red Neuronal Dinámica: Soft Sensor Recurrente DBP", "RAQUEL", "Soft Sensor DBP")

# Figura 3 arriba full-width (ratio 2.71 -> 12.49 x 3.65!)
add_image_fit(s11, "fig3_softsensor_dbp.png", 0.42, 1.00, 12.49, 3.65,
              "(a) Estimación de velocidad q̇₂ en trayectoria T₁ no vista (150 g con ruido);  (b) Error relativo L₂ frente a 3 líneas base (5 trayectorias)")

# Tabla comparativa abajo izquierda + Tarjeta ruido AX-12A derecha
add_textbox(s11, 0.42, 4.76, 7.1, 0.28, "Generalización en 5 Trayectorias No Vistas (40–150 g, σ_q = 0.0005 rad)",
            size=12.5, bold=True, color=PURPLE)
add_table(s11, 0.42, 5.06, 7.25, 1.84,
          ["Estimador de velocidad q̇₂", "Media ± std (5 tray.)", "Peor caso", "T₁ (150 g)"],
          [
              ["Diferenciador numérico causal", "12.16% ± 2.40%", "15.00%", "12.95%"],
              ["MLP estático (sin recurrencia)", "12.24% ± 2.75%", "15.04%", "14.68%"],
              ["Observador Luenberger (nom. 0 g)", "121.97% ± 62.96%", "187.03%", "187.03%"],
              ["RNN-DBP Recurrente (Propuesto)", "9.02% ± 1.72%", "11.43%", "9.88%"],
          ],
          col_widths=[3.10, 1.65, 1.25, 1.25], font_size=10.5, highlight_rows=[3])

add_card(s11, 7.86, 4.76, 5.05, 2.14,
         "Robustez OOD y Ruido Real del Encoder AX-12A",
         [
             ("Repetibilidad (5 semillas en T₁): ", "9.53% ± 0.12% (baja varianza)."),
             ("Familia OOD multi-senoidal (100 g): ", "9.49% vs. 10.07% sin reentrenar."),
             ("Cuantización AX-12A (0.00148 rad): ", "17.57% vs. 36.75% del diferenciador (−52%)."),
             ("Peor caso 1-LSB (0.0050 rad): ", "36.88% vs. 123.58% del diferenciador (−70%)."),
         ],
         accent=TEAL, fill=SOFT_BL, title_size=13, body_size=11.5)

add_notes(s11, """
RAQUEL (Diapositiva 11 — 55 segundos):
Aplicando el algoritmo Dynamic Backpropagation (formulación Softsensor2) entrenamos una red neuronal recurrente de 12 neuronas para estimar la velocidad del hombro sin tacómetro, usando solo la posición ruidosa del encoder y el torque.
En 5 trayectorias completamente nuevas entre 40 y 150 gramos, nuestra red recurrente logra 9.02% de error relativo, superando al diferenciador numérico, a un MLP estático sin memoria y a un observador analítico de Luenberger —que falla con 122% porque no conoce la carga de 150 gramos.
Lo más valioso se ve al probar con el ruido real de cuantización del encoder de 10 bits del AX-12A: cuando el diferenciador colapsa al 123%, nuestro Soft Sensor DBP mantiene el error en 36.9%, reduciendo el error en 70%. Ahora Yasmín nos mostrará la integración en vivo en Simulink.
""")


# ==============================================================================
# SLIDE 12 — YASMÍN: INTEGRACIÓN TOTAL EN MATLAB ONLINE / SIMULINK
# ==============================================================================
s12 = new_slide(12, "Integración en MATLAB Online / Simulink (0 Toolboxes Pagos)", "YASMÍN", "Simulink 59 Bloq.")

# Figura 11 izquierda (ratio 1.52 -> 7.65 x 5.20!)
add_image_fit(s12, "fig11_simulink_integrado.png", 0.42, 1.00, 7.65, 5.90,
              "(a) Superficie Supervisor Difuso Mamdani;  (b) 3 Modos de Control en Simulink (150 g);  (c) DBP 100 Hz;  (d) Barrido ruido AX-12A")

# 3 tarjetas técnicas simples a la derecha
add_card(s12, 8.24, 1.00, 4.67, 1.88,
         "Simulink (.slx · 59 Bloques · 0 Toolboxes)",
         [
             ("PID No Lineal + Cinemática Directa XYZ: ", "bloque MATLAB Fcn (θ₁,θ₂,θ₃ → x,y,z mm) en Scope_Cartesiano_XYZ_mm mostrando A→B→C."),
             ("Cero toolboxes pagos: ", "ode4 (1 ms), 7/7 Mux homogéneos, Mamdani en MATLAB puro."),
         ],
         accent=EMERALD, fill=SOFT_GR, title_size=12.5, body_size=11.3, space_after=3)

add_card(s12, 8.24, 2.98, 4.67, 1.90,
         "Supervisor Difuso + PID Difuso-Lyapunov",
         [
             ("Supervisor Facial (c₁, Δp): ", "10/10 autorizados sin error, bloquea rostro externo real (u=0.178) y #14 en Home; CAUTELA v=75%."),
             ("PID Difuso Mamdani-Lyapunov: ", "ajusta Kp, Ki, Kv respetando Lyapunov → baja error a 3.04 mm (8/8 y 12/12)."),
         ],
         accent=TEAL, fill=SOFT_BL, title_size=12.5, body_size=11.3, space_after=3)

add_card(s12, 8.24, 5.01, 4.67, 1.89,
         "Soft Sensor DBP en Vivo a 100 Hz",
         [
             ("Bloque Unit Delay recurrente: ", "sincronizado 2:1 con el control a 200 Hz mediante Rate Transition sin retardo."),
             ("Resultado en Scope_SoftSensor_DBP: ", "8.57%–8.90% vs. 13.17%–13.26% del diferenciador."),
         ],
         accent=NAVY, fill=WHITE, title_size=12.5, body_size=11.3, space_after=3)

add_notes(s12, """
YASMÍN (Diapositiva 12 — 55 segundos):
Integramos todos los métodos del curso en Sistema_Integrado_3GDL_Simulink.slx con 59 bloques estándar y cero toolboxes pagos.
Como recomendó el profesor, la salida articular [theta1, theta2, theta3] entra directamente a un bloque MATLAB Function de Cinemática Directa DH (Cinematica_Directa_DH_XYZ) conectado a Scope_Cartesiano_XYZ_mm para visualizar en tiempo real el paso de Punto A (Home) a Punto B (Pick) y Punto C (Estación).
Además acopla en vivo el Supervisor Difuso Mamdani (FAR 6%, bloqueo de #14), el controlador conmutable a 200 Hz (PID-Lyapunov 3.36 mm, PID-Difuso 3.04 mm, CTC-NSGA-II 0.62 mm) y el Soft Sensor DBP a 100 Hz con Unit Delay.
""")


# ==============================================================================
# SLIDE 13 — YASMÍN: LÓGICA DIFUSA MAMDANI 7×7 (ESTACIONAMIENTO ROBOT MÓVIL)
# ==============================================================================
s13m = new_slide(13, "Lógica Difusa Mamdani 7×7: Estacionamiento del Robot Móvil", "YASMÍN", "Móvil Difuso 7×7")

# Figura 12 arriba full-width (ratio ~3.0 -> 12.49 x 4.18!)
add_image_fit(s13m, "fig12_estacionamiento_movil_difuso.png", 0.42, 0.98, 12.49, 4.18,
              "(a) Tabla BaseReg 7×7 corregida (antisimétrica y monótona);  (b) Convergencia de 7 peores casos vs. fallo original;  (c) Timón δ(k)")

# 3 tarjetas claras abajo
add_card(s13m, 0.42, 5.28, 4.02, 1.66,
         "Fallo de la Tabla Original",
         [
             ("Diagnóstico (fuzzycarz_modificado.m): ", "signos invertidos en filas LV, LU y LB (giraban al lado opuesto)."),
             ("Resultado inicial: ", "solo 1/8 peores casos y 5/63 (7.9%) en malla (retrocedía a y = −232)."),
         ],
         accent=CRIMSON, fill=SOFT_RD, title_size=12.5, body_size=11.0, space_after=2.5)

add_card(s13m, 4.66, 5.28, 4.02, 1.66,
         "BaseReg 7×7 Corregida (Física)",
         [
             ("Simetría exacta: ", "BaseReg(8−r, 8−c) = 8 − BaseReg(r, c), centro (VE, CE) = ZE (4)."),
             ("Monotonicidad estricta: ", "δ > 0 disminuye φ (horario) y δ < 0 aumenta φ sin saltos arbitrarios."),
         ],
         accent=TEAL, fill=SOFT_BL, title_size=12.5, body_size=11.0, space_after=2.5)

add_card(s13m, 8.90, 5.28, 4.01, 1.66,
         "Validación en Peores Casos",
         [
             ("Peores 8 casos (invertidos −85°/260°): ", "8/8 (100%), |Δx| ≤ 0.42 u, |Δφ| = 2.0°."),
             ("Malla completa (63 poses): ", "63/63 (100%), máx |Δx| = 1.10 u, máx |Δφ| = 2.76°."),
         ],
         accent=EMERALD, fill=SOFT_GR, title_size=12.5, body_size=11.0, space_after=2.5)

add_notes(s13m, """
YASMÍN (Diapositiva 13 — 50 segundos):
Cumpliendo la segunda actividad del trabajo final, analizamos el script fuzzycarz_modificado.m del robot móvil y comprobamos que la tabla BaseReg original tenía signos invertidos en las filas LV, LU y LB, por lo que fallaba en 7 de 8 peores casos y solo aprobaba 5 de 63 poses (7.9%).
A partir de la cinemática real del vehículo —donde un timón positivo reduce el ángulo phi— construimos una tabla 7x7 exactamente antisimétrica y monótona con centro ZE en (VE, CE).
Al probarla en los peores casos extremos —esquinas con el robot mirando hacia abajo a -85 o 260 grados, y cruces de 20 a 75— logra 8 de 8 y 63 de 63 (100% de estacionamiento correcto) con error lateral menor a 1.1 unidades y error angular menor a 2.8 grados.
""")


# ==============================================================================
# SLIDE 14 — YASMÍN: DEMOSTRACIÓN FUNCIONAL EN VIVO (SIMULINK + MÓVIL + MUJOCO)
# ==============================================================================
s13 = new_slide(14, "Demostración Funcional en Vivo: Simulink (A→B→C) + Móvil Difuso", "YASMÍN", "Demo en Vivo")

# 3 pasos gigantes ultra claros para la demo en vivo
demo_steps = [
    ("PASO 1 · BRAZO 3 GDL (A→B→C EN SIMULINK)", "cd matlab/\nDemo_Animacion_5_Rostros_Simulink\n5 integrantes → A(Home)→B→C + externo real BLOQUEADO", EMERALD),
    ("PASO 2 · MODELO .SLX + CINEMÁTICA XYZ", "Ejecutar_Demo_Simulink_Integrado\nAbre Sistema_Integrado_3GDL_Simulink.slx (59 bloques)\nScope_Cartesiano_XYZ_mm · PID · DBP Unit Delay", TEAL),
    ("PASO 3 · MÓVIL DIFUSO 7×7 + MUJOCO 3D", "Estacionamiento_Robot_Movil_Difuso (8/8 peores)\nEJECUTAR_DEMO.bat (MuJoCo 3D: botón DEMO 5 ROSTROS)\nSuite verificada: 118/118 PASS", NAVY),
]
for i, (dt, db, col) in enumerate(demo_steps):
    dx = 0.42 + i * 4.24
    add_rect(s13, dx, 1.04, 4.00, 1.72, WHITE, col, 1.6, rounded=True)
    add_rect(s13, dx, 1.04, 4.00, 0.36, col)
    add_textbox(s13, dx + 0.10, 1.06, 3.80, 0.32, dt, size=11.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s13, dx + 0.12, 1.48, 3.76, 1.18, db, size=12, color=TEXT, align=PP_ALIGN.CENTER)

# Tabla oficial de los 5 escenarios que salen en vivo en Simulink
add_textbox(s13, 0.42, 2.94, 12.4, 0.32, "Resultados Reproducibles en Vivo dentro de Simulink (Planta 3 GDL con Carga Real de 150 g)",
            size=14, bold=True, color=NAVY)
add_table(s13, 0.42, 3.30, 12.49, 2.74,
          ["Escenario Ejecutado en Simulink (150 g)", "Error Final [mm]", "RMS [°]", "Sat. [%]", "D_max [%]", "DBP vs. Diff [%]"],
          [
              ["Modo 1: PID-Lyapunov  (Amit #1, NOMINAL v=100%)",           "3.36",  "0.68", "0.0", "27.7", "8.90 vs. 13.26"],
              ["Modo 2: PID-Difuso Mamdani  (Amit #1, NOMINAL v=100%)",     "3.04",  "0.63", "0.0", "27.7", "8.88 vs. 13.26"],
              ["Modo 3: CTC-PID NSGA-II  (Amit #1, NOMINAL v=100%)",        "0.62",  "0.48", "0.0", "27.9", "8.57 vs. 13.17"],
              ["Modo 2: PID-Difuso  (Yasmin #13, CAUTELA v=75%)",           "2.90",  "0.56", "0.0", "29.6", "10.91 vs. 16.03"],
              ["Modo 2: Bloqueo Externo Real  (No registrado, c₁=52.5%, u=0.178)", "Q_HOME","0.00", "0.0", "—",    "Estacionario"],
              ["Modo 2: Bloqueo Ambiguo  (Muestra #14 Val-15, u=0.160)",    "Q_HOME","0.00", "0.0", "—",    "Estacionario"],
          ],
          col_widths=[5.55, 1.50, 1.05, 1.05, 1.25, 2.09], font_size=11.0, highlight_rows=[1, 2, 4])

# Franja de acción en vivo
add_rect(s13, 0.42, 6.18, 12.49, 0.66, SOFT_GR, EMERALD, 1.2, rounded=True)
add_textbox(s13, 0.56, 6.26, 12.20, 0.48,
            "▶  PAUSA PARA DEMO EN VIVO: Compartimos pantalla en MATLAB Online (Simulink) y mostramos los Scopes y el modelo 3D.",
            size=13.5, bold=True, color=EMERALD, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

add_notes(s13, """
YASMÍN (Diapositiva 14 — Demo en vivo, 2 minutos):
[Aquí comparte pantalla en MATLAB Online].
Mostramos en vivo los dos sistemas completos:
1. En matlab/ corremos Demo_Animacion_5_Rostros_Simulink: al reconocer cada rostro no visto de los 5 integrantes (Amit, Franklin, José Luis, Raquel y Yasmín), el brazo ejecuta el recorrido de 3 puntos Punto A (Home) → Punto B (Pick) → Punto C (Estación) con 150 g; al finalizar, cuando ingresa la foto real de una persona externa no registrada, el MLP arroja solo 52.5% de confianza (< 60%) y el Supervisor Difuso Mamdani la bloquea en Punto A (Home) con u = 0.178.
2. Abrimos Sistema_Integrado_3GDL_Simulink.slx (59 bloques): mostramos el bloque Cinematica_Directa_DH_XYZ y su Scope_Cartesiano_XYZ_mm, el PID No Lineal/Difuso a 200 Hz y el Soft Sensor DBP con Unit Delay.
3. Ejecutamos Estacionamiento_Robot_Movil_Difuso para ver en vivo los 8 peores casos del robot móvil estacionando al 100% con la matriz BaseReg 7x7 corregida.
""")


# ==============================================================================
# SLIDE 15 — YASMÍN: ANÁLISIS CRÍTICO, LIMITACIONES, SEGURIDAD ISO Y ÉTICA
# ==============================================================================
s14 = new_slide(15, "Análisis Crítico: Limitaciones Honestas, Seguridad ISO y Ética", "YASMÍN", "Análisis Crítico")

# Matriz 2x2 muy limpia y fácil de explicar
add_card(s14, 0.42, 1.08, 6.08, 2.74,
         "1. Simulación vs. Hardware Físico",
         [
             ("Qué sí valida MuJoCo (10⁻¹⁷ m): ", "consistencia algebraica exacta entre Python, MATLAB y el solucionador físico."),
             ("Qué NO valida aún: ", "holguras mecánicas, flexibilidad estructural, retardos de bus serie ni dinámica eléctrica real del servomotor."),
             ("Trabajo futuro: ", "validación experimental en banco físico instrumentado."),
         ],
         accent=NAVY, fill=WHITE, title_size=14, body_size=12.5)

add_card(s14, 6.82, 1.08, 6.09, 2.74,
         "2. Restricción Térmica del Actuador AX-12A",
         [
             ("Límite físico inevitable: ", "a 150 g, el par estático de gravedad (0.70 N·m) supera el par continuo del AX-12A (0.30 N·m)."),
             ("Solución operativa: ", "respetar ciclo de trabajo intermitente D_max ≤ 28% (1 maniobra cada ≥ 7 s) o migrar a actuadores de mayor par continuo."),
         ],
         accent=AMBER, fill=SOFT_AM, title_size=14, body_size=12.5)

add_card(s14, 0.42, 4.04, 6.08, 2.82,
         "3. Seguridad Robótica (ISO 10218 / ISO/TS 15066)",
         [
             ("Sin detección de vida (anti-spoofing): ", "una fotografía impresa o pantalla podría activar un clasificador facial 2D."),
             ("Alcance estricto: ", "la visión se limita a disparador simulado de estación y nunca reemplaza barreras físicas ni paros de emergencia certificados."),
             ("Mitigación futura: ", "cámara RGB-D + liveness + enclavamiento por hardware."),
         ],
         accent=CRIMSON, fill=SOFT_RD, title_size=14, body_size=12.5)

add_card(s14, 6.82, 4.04, 6.09, 2.82,
         "4. Muestra Facial, Ética y Sesgo Demográfico",
         [
             ("Tamaño muestral acotado: ", "50 fotos deduplicadas (IC95% [76.2%, 94.4%]); Raquel sin hold-out; 200 OOD sintéticos + 1 prueba demostrativa externa real (FAR estadístico externo requiere muestra amplia)."),
             ("Consentimiento informado: ", "fotos voluntarias y revocables solo de los 5 coautores, para uso académico UNI y depuración al cerrar el curso."),
             ("Sesgo demográfico: ", "no generalizable a poblaciones abiertas sin captura multi-sesión."),
         ],
         accent=PURPLE, fill=WHITE, title_size=14, body_size=12.5)

add_notes(s14, """
YASMÍN (Diapositiva 15 — 50 segundos):
Cerramos con un análisis crítico y honesto de las limitaciones reales del sistema:
1. Toda la verificación es en simulación de software; antes de pasar a un robot real habría que modelar holguras y dinámica eléctrica.
2. En carga máxima de 150 gramos, el límite térmico continuo del AX-12A impone trabajar en ciclos intermitentes de máximo 28%.
3. En seguridad industrial, un modelo facial 2D sin prueba de vida no reemplaza un enclavamiento certificado ISO 10218; por eso se restringe a disparador de estación en simulación.
4. En ética y datos, todas las imágenes cuentan con consentimiento voluntario de los 5 coautores y reconocemos las limitaciones de una muestra pequeña y homogénea.
""")


# ==============================================================================
# SLIDE 16 — YASMÍN: CONCLUSIONES Y CIERRE VERIFICABLE (118/118)
# ==============================================================================
s15 = new_slide(16, "Conclusiones Clave y Verificación Reproducible", "YASMÍN", "Conclusiones")

# 4 tarjetas resumen de conclusiones
concl = [
    ("Modelado Exacto", "DH (DHL) + Lagrange + MuJoCo\nConsistencia 9.02×10⁻¹⁷ m\nCinemática Directa XYZ en .slx", NAVY),
    ("Control Robusto", "Ganancias sustentadas (Lyapunov)\n3 leyes aprueban 8/8 y 12/12\n#8: 0.02 · #10: 0.62 · Dif: 3.04 mm", CRIMSON),
    ("IA + Móvil Difuso 7×7", "MLP 88% CV (brecha 3.34%)\nSupervisor Difuso: FAR 6.0%\nMóvil 7×7: 63/63 (100%)", PURPLE),
    ("Soft Sensor + Simulink", "DBP: 9.02% (−70% en 1-LSB)\n59 bloques · 0 toolboxes pagos\nRecorrido 3 pts: A→B→C", EMERALD),
]
for i, (ct, cb, col) in enumerate(concl):
    cx = 0.42 + i * 3.16
    add_rect(s15, cx, 1.15, 2.98, 2.45, WHITE, col, 1.5, rounded=True)
    add_rect(s15, cx, 1.15, 2.98, 0.48, col)
    add_textbox(s15, cx + 0.10, 1.19, 2.78, 0.40, ct, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(s15, cx + 0.14, 1.72, 2.70, 1.78, cb, size=13.5, color=TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

# Banner central de evidencia verificable
add_rect(s15, 0.42, 3.88, 12.49, 1.72, NAVY, None, 0, rounded=True)
add_textbox(s15, 0.65, 4.02, 12.0, 0.46, "EVIDENCIA 100% REPRODUCIBLE — REPOSITORIO GITHUB (rama trabajo-final-3gdl)",
            size=15.5, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC), align=PP_ALIGN.CENTER)
add_textbox(s15, 0.65, 4.56, 12.0, 0.88,
            "118 / 118 Pruebas Automáticas PASS  (Unitarias · Lazo Cerrado · Regresión Cruzada · XML Simulink · Móvil 7×7)\nInforme Técnico Integral (12 figuras 300 DPI, 24 tablas, Anexos)  ·  Simulink 59 bloques (.slx)  ·  MuJoCo 3D",
            size=13.5, color=WHITE, align=PP_ALIGN.CENTER)

# Mensaje de cierre y preguntas
add_rect(s15, 0.42, 5.84, 12.49, 0.98, SOFT_GR, EMERALD, 1.4, rounded=True)
add_textbox(s15, 0.60, 5.96, 12.1, 0.42, "¡Muchas gracias por su atención!  —  Grupo 2 (Amit, Franklin, José Luis, Raquel y Yasmín)",
            size=17.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_textbox(s15, 0.60, 6.42, 12.1, 0.30, "Quedamos atentos a sus preguntas y comentarios.",
            size=13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

add_notes(s15, """
YASMÍN (Diapositiva 16 — 35 segundos):
En conclusión, logramos integrar de forma verificable y reproducible los cuatro pilares del sistema:
- Modelado cinemático-dinámico exacto verificado contra MuJoCo.
- Tres leyes de control robustas que cumplen 8 de 8 escenarios y 12 de 12 barridos con análisis ZOH y térmico.
- Visión facial con control riguroso de sobreajuste, Supervisor Difuso Mamdani (FAR 6%) y tabla difusa 7×7 para el robot móvil (63/63).
- Y el Soft Sensor recurrente DBP ejecutándose en vivo a 100 Hz dentro de Simulink (59 bloques con Cinemática Directa XYZ), todo respaldado por 118 de 118 pruebas automáticas en nuestro repositorio GitHub.
Muchas gracias, profesor; los 5 integrantes quedamos listos para responder sus preguntas.
""")

prs.save(str(OUT_PPTX))
print("PPTX GENERADO OK:", OUT_PPTX)
print("Total slides:", len(prs.slides))
