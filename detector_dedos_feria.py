"""
╔══════════════════════════════════════════════════════╗
║   CONTADOR DE DEDOS EN TIEMPO REAL - FERIA FP DAW   ║
║   Desarrollado con MediaPipe + OpenCV + Python       ║
╚══════════════════════════════════════════════════════╝

Requisitos:
    pip install opencv-python mediapipe numpy

Uso:
    python detector_dedos_feria.py

Teclas:
    Q / ESC → Salir
    F       → Pantalla completa / ventana
    R       → Resetear contador máximo
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import sys

# ──────────────────────────────────────────────
#  CONFIGURACIÓN
# ──────────────────────────────────────────────
CAMARA_ID           = 0
ANCHO_VENTANA       = 1280
ALTO_VENTANA        = 720
MAX_MANOS           = 6       # MediaPipe puede trackear hasta 2 por defecto, subimos
CONFIANZA_DETECCION = 0.7
CONFIANZA_TRACKING  = 0.6
FPS_OBJETIVO        = 30
SUAVIZADO_FRAMES    = 4       # media móvil para evitar parpadeo

# Colores BGR
C_NEON_VERDE   = (0,   255, 150)
C_NEON_CYAN    = (0,   220, 255)
C_NEON_NARANJA = (0,   140, 255)
C_NEON_ROSA    = (200,  60, 255)
C_NEON_AZUL    = (255, 100,  50)
C_FONDO_HUD    = (5,    5,   15)

# Colores por mano (se rota si hay más)
PALETA_MANOS = [
    (0,   255, 150),   # verde neón
    (0,   200, 255),   # cyan
    (255, 100,  50),   # azul
    (200,  60, 255),   # rosa
    (0,   140, 255),   # naranja
    (50,  255, 200),   # turquesa
]

# Índices de los landmarks de la punta de cada dedo
PUNTA_DEDOS = [4, 8, 12, 16, 20]   # pulgar, índice, corazón, anular, meñique
# Nudillo central (referencia para comparar si dedo está extendido)
NUDILLO     = [3, 6, 10, 14, 18]


# ──────────────────────────────────────────────
#  UTILIDADES DE DIBUJO
# ──────────────────────────────────────────────

def texto_sombra(img, texto, pos, escala, color, grosor=2, fuente=cv2.FONT_HERSHEY_DUPLEX):
    x, y = pos
    cv2.putText(img, texto, (x+2, y+2), fuente, escala, (0,0,0), grosor+2, cv2.LINE_AA)
    cv2.putText(img, texto, (x,   y),   fuente, escala, color,   grosor,   cv2.LINE_AA)


def panel_hud(img, x, y, ancho, alto, alpha=0.65, borde=(40,40,90)):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x+ancho, y+alto), (5, 5, 18), -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    cv2.rectangle(img, (x, y), (x+ancho, y+alto), borde, 1)


def pulso(t, c1, c2, vel=2.0):
    f = (np.sin(t * vel) + 1) / 2
    return tuple(int(c1[i]*(1-f) + c2[i]*f) for i in range(3))


def esquinas_hud(img, x, y, w, h, color, tam=20, grosor=3):
    cv2.line(img, (x,     y),     (x+tam, y),     color, grosor)
    cv2.line(img, (x,     y),     (x,     y+tam), color, grosor)
    cv2.line(img, (x+w,   y),     (x+w-tam, y),   color, grosor)
    cv2.line(img, (x+w,   y),     (x+w,   y+tam), color, grosor)
    cv2.line(img, (x,     y+h),   (x+tam, y+h),   color, grosor)
    cv2.line(img, (x,     y+h),   (x,     y+h-tam), color, grosor)
    cv2.line(img, (x+w,   y+h),   (x+w-tam, y+h), color, grosor)
    cv2.line(img, (x+w,   y+h),   (x+w,   y+h-tam), color, grosor)


def dibujar_digito_7seg(img, digito, cx, cy, escala=1.0, color=(0,255,150), grosor=6):
    """
    Dibuja un dígito estilo 7 segmentos centrado en (cx, cy).
    escala=1.0 → aprox 80x120 px
    """
    W  = int(50 * escala)
    H  = int(80 * escala)
    g  = max(2, int(grosor * escala))
    ox = cx - W//2
    oy = cy - H//2

    # Segmentos: (x1,y1) -> (x2,y2)
    segs = {
        'a': ((ox+5,    oy),        (ox+W-5,  oy)),          # top
        'b': ((ox+W,    oy+5),      (ox+W,    oy+H//2-5)),   # top-right
        'c': ((ox+W,    oy+H//2+5),(ox+W,    oy+H-5)),       # bot-right
        'd': ((ox+5,    oy+H),      (ox+W-5,  oy+H)),        # bot
        'e': ((ox,      oy+H//2+5),(ox,       oy+H-5)),      # bot-left
        'f': ((ox,      oy+5),      (ox,       oy+H//2-5)),  # top-left
        'g': ((ox+5,    oy+H//2),   (ox+W-5,  oy+H//2)),    # middle
    }
    # Mapa de segmentos activos por dígito
    mapa = {
        0: 'abcdef',
        1: 'bc',
        2: 'abdeg',
        3: 'abcdg',
        4: 'bcfg',
        5: 'acdfg',
        6: 'acdefg',
        7: 'abc',
        8: 'abcdefg',
        9: 'abcdfg',
    }
    activos = mapa.get(digito, 'abcdefg')
    apagado = tuple(max(0, c//6) for c in color)  # muy oscuro

    for nombre, (p1, p2) in segs.items():
        c = color if nombre in activos else apagado
        cv2.line(img, p1, p2, c, g, cv2.LINE_AA)


# ──────────────────────────────────────────────
#  LÓGICA DE CONTEO DE DEDOS
# ──────────────────────────────────────────────

def palma_hacia_camara(landmarks, lado):
    """
    Detecta si la palma mira hacia la cámara usando el producto vectorial
    de dos vectores de la palma (muñeca→índice, muñeca→meñique).
    La componente Z del resultado indica la orientación de la normal.
    Este método es robusto e independiente de la escala y la distancia.
    """
    # Landmarks clave: muñeca=0, base índice=5, base meñique=17
    w  = landmarks[0]
    i5 = landmarks[5]
    i17= landmarks[17]

    # Vectores 2D en plano de imagen (X,Y) son suficientes para el signo
    v1 = (i5.x  - w.x,  i5.y  - w.y)   # muñeca → base índice
    v2 = (i17.x - w.x,  i17.y - w.y)   # muñeca → base meñique

    # Producto vectorial escalar (componente Z del cross product)
    cross_z = v1[0]*v2[1] - v1[1]*v2[0]

    # Para mano derecha (en imagen espejada): cross_z > 0 → palma hacia cámara
    # Para mano izquierda: invertido
    if lado == 'Right':
        return cross_z > 0
    else:
        return cross_z < 0


def contar_dedos_mano(landmarks, lado):
    """
    Cuenta dedos extendidos correctamente en cualquier orientación de la palma.
    """
    dedos = 0
    palma_frente = palma_hacia_camara(landmarks, lado)

    # ── Pulgar ────────────────────────────────────────────────────────
    # Cuando la palma mira hacia la cámara, el pulgar extendido apunta
    # hacia afuera del lado de la mano → la dirección X se invierte.
    px_tip = landmarks[PUNTA_DEDOS[0]].x   # lm 4
    px_nuc = landmarks[NUDILLO[0]].x       # lm 3

    if lado == 'Right':
        extendido = px_tip < px_nuc if palma_frente else px_tip > px_nuc
    else:
        extendido = px_tip > px_nuc if palma_frente else px_tip < px_nuc

    if extendido:
        dedos += 1

    # ── Dedos 2-5 ────────────────────────────────────────────────────
    # La punta más arriba que el nudillo (Y menor) = extendido.
    # Válido en ambas orientaciones con la mano levantada.
    for i in range(1, 5):
        py_tip = landmarks[PUNTA_DEDOS[i]].y
        py_nuc = landmarks[NUDILLO[i]].y
        if py_tip < py_nuc - 0.02:
            dedos += 1

    return dedos


def bbox_mano(landmarks, W, H, margen=30):
    """Bounding box de una mano en píxeles."""
    xs = [lm.x * W for lm in landmarks]
    ys = [lm.y * H for lm in landmarks]
    x1 = max(0,  int(min(xs)) - margen)
    y1 = max(0,  int(min(ys)) - margen)
    x2 = min(W,  int(max(xs)) + margen)
    y2 = min(H,  int(max(ys)) + margen)
    return x1, y1, x2, y2


def punto_px(lm, W, H):
    return int(lm.x * W), int(lm.y * H)


# ──────────────────────────────────────────────
#  CLASE PRINCIPAL
# ──────────────────────────────────────────────

class DetectorDedosFeria:

    def __init__(self):
        # MediaPipe Hands
        self.mp_hands   = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_MANOS,
            min_detection_confidence=CONFIANZA_DETECCION,
            min_tracking_confidence=CONFIANZA_TRACKING,
        )

        # Cámara
        self.cap = cv2.VideoCapture(CAMARA_ID)
        if not self.cap.isOpened():
            print(f"[ERROR] No se puede abrir la cámara {CAMARA_ID}")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  ANCHO_VENTANA)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_VENTANA)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_OBJETIVO)

        # Estado
        self.max_dedos      = 0
        self.max_manos      = 0
        self.pantalla_comp  = False
        self.t_inicio       = time.time()
        self.historial_ded  = []
        self.historial_man  = []
        self.fps_real       = 0
        self.t_prev         = time.time()

        print("╔══════════════════════════════════╗")
        print("║  DETECTOR DE DEDOS - FERIA FP    ║")
        print("╠══════════════════════════════════╣")
        print("║  Q / ESC  →  Salir               ║")
        print("║  F        →  Pantalla completa   ║")
        print("║  R        →  Reset máximo        ║")
        print("╚══════════════════════════════════╝")

    # ─── SUAVIZADO ───────────────────────────

    def suavizar(self, historial, valor):
        historial.append(valor)
        if len(historial) > SUAVIZADO_FRAMES:
            historial.pop(0)
        return int(round(sum(historial) / len(historial)))

    # ─── DIBUJO MANOS ────────────────────────

    def dibujar_mano(self, frame, landmarks_list, lado, idx, n_dedos, t):
        H, W = frame.shape[:2]
        lms  = landmarks_list
        color = PALETA_MANOS[idx % len(PALETA_MANOS)]
        color_p = pulso(t + idx * 0.8, color, (255,255,255), vel=2.5)

        # ── Esqueleto de la mano ──────────────────────
        conexiones = self.mp_hands.HAND_CONNECTIONS
        for c in conexiones:
            p1 = punto_px(lms[c[0]], W, H)
            p2 = punto_px(lms[c[1]], W, H)
            cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)

        # ── Puntos landmarks ─────────────────────────
        for i, lm in enumerate(lms):
            px, py = punto_px(lm, W, H)
            radio = 8 if i in PUNTA_DEDOS else 4
            cv2.circle(frame, (px, py), radio, color_p, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), radio, (0,0,0),  1,  cv2.LINE_AA)

        # ── Resaltar puntas extendidas ────────────────
        # (detectar cuáles están up comparando igual que en contar_dedos)
        for i in range(1, 5):
            py_tip = lms[PUNTA_DEDOS[i]].y
            py_nuc = lms[NUDILLO[i]].y
            if py_tip < py_nuc - 0.02:
                px2, py2 = punto_px(lms[PUNTA_DEDOS[i]], W, H)
                cv2.circle(frame, (px2, py2), 12, color_p, -1, cv2.LINE_AA)
                cv2.circle(frame, (px2, py2), 12, (255,255,255), 1, cv2.LINE_AA)
        # Pulgar
        if lado == 'Right' and lms[4].x > lms[3].x:
            pp = punto_px(lms[4], W, H)
            cv2.circle(frame, pp, 12, color_p, -1, cv2.LINE_AA)
        elif lado == 'Left' and lms[4].x < lms[3].x:
            pp = punto_px(lms[4], W, H)
            cv2.circle(frame, pp, 12, color_p, -1, cv2.LINE_AA)

        # ── BBox con esquinas HUD ─────────────────────
        x1, y1, x2, y2 = bbox_mano(lms, W, H)
        esquinas_hud(frame, x1, y1, x2-x1, y2-y1, color, tam=18, grosor=2)

        # ── Etiqueta con número de dedos ──────────────
        mid_x = (x1 + x2) // 2
        label_y = y1 - 12 if y1 > 40 else y2 + 28
        etq = f"{n_dedos} dedo{'s' if n_dedos != 1 else ''}"
        (tw, th), _ = cv2.getTextSize(etq, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
        lx = mid_x - tw//2
        cv2.rectangle(frame, (lx-5, label_y-th-3), (lx+tw+5, label_y+4), (8,8,20), -1)
        cv2.rectangle(frame, (lx-5, label_y-th-3), (lx+tw+5, label_y+4), color, 1)
        texto_sombra(frame, etq, (lx, label_y), 0.6, color, grosor=1)

    # ─── HUD PRINCIPAL ───────────────────────

    def dibujar_hud(self, frame, n_dedos, n_manos, t):
        H, W = frame.shape[:2]
        t_rel = time.time() - self.t_inicio
        m, s  = divmod(int(t_rel), 60)

        # ── PANEL CENTRAL: número de dedos ────────────────
        pw, ph = 400, 170
        px = W//2 - pw//2
        py = 10
        panel_hud(frame, px, py, pw, ph, alpha=0.72)

        # Título
        tit = "DEDOS DETECTADOS"
        (tw, _), _ = cv2.getTextSize(tit, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        texto_sombra(frame, tit, (px + pw//2 - tw//2, py+24), 0.55, (160,160,210))

        # Número grande 7 segmentos
        decena = n_dedos // 10
        unidad = n_dedos  % 10
        cy_seg = py + ph//2 + 20
        if n_dedos >= 10:
            dibujar_digito_7seg(frame, decena, px + pw//2 - 45, cy_seg,
                                escala=1.3, color=C_NEON_CYAN, grosor=7)
            dibujar_digito_7seg(frame, unidad, px + pw//2 + 45, cy_seg,
                                escala=1.3, color=C_NEON_CYAN, grosor=7)
        else:
            dibujar_digito_7seg(frame, unidad, px + pw//2, cy_seg,
                                escala=1.5, color=C_NEON_CYAN, grosor=8)

        # Sub-info: manos
        sub = f"{n_manos} mano{'s' if n_manos != 1 else ''} detectada{'s' if n_manos != 1 else ''}"
        (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
        color_sub = pulso(t, C_NEON_VERDE, C_NEON_CYAN, vel=1.2) if n_manos > 0 else (70,70,100)
        texto_sombra(frame, sub, (px + pw//2 - sw//2, py+ph-10), 0.5, color_sub, grosor=1)

        # ── PANEL LATERAL IZQUIERDO ───────────────────────
        panel_hud(frame, 10, 10, 200, 130, alpha=0.68)
        texto_sombra(frame, "1er DAW",       (22, 36),  0.55, (120,180,255))
        texto_sombra(frame, "FERIA FP",      (22, 62),  0.80, C_NEON_NARANJA, grosor=2)
        texto_sombra(frame, f"MAX dedos: {self.max_dedos}", (22, 92),  0.55, (200,200,200))
        texto_sombra(frame, f"MAX manos: {self.max_manos}", (22, 115), 0.50, (150,150,150))
        texto_sombra(frame, f"{m:02d}:{s:02d}", (22, 135), 0.50, (100,200,100))

        # ── FPS ──────────────────────────────────────────
        texto_sombra(frame, f"FPS {self.fps_real:.0f}", (W-95, H-15), 0.42, (60,60,60), grosor=1)

        # ── MENSAJE si no hay manos ───────────────────────
        if n_manos == 0:
            msg = "LEVANTA LA MANO!"
            (mw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 1.5, 2)
            alpha_b = (np.sin(t * 2.8) + 1) / 2
            cb = tuple(int(c * alpha_b) for c in C_NEON_VERDE)
            texto_sombra(frame, msg, (W//2 - mw//2, H//2), 1.5, cb, grosor=2)

        # ── TICKER INFERIOR ──────────────────────────────
        cy = H - 36
        panel_hud(frame, 0, cy, W, 36, alpha=0.62)
        ticker = "  Acércate y muestra los dedos  •  Python + MediaPipe  •  IA en tiempo real  •  DAW Feria FP  "
        vel   = 80
        desp  = int((t_rel * vel) % (W + len(ticker) * 9))
        texto_sombra(frame, ticker, (W - desp + 10, cy+24), 0.48, (80, 200, 255), grosor=1)

        # ── Líneas de scan (efecto CRT sutil) ────────────
        scan = np.zeros_like(frame, dtype=np.uint8)
        for yy in range(0, H, 3):
            cv2.line(scan, (0, yy), (W, yy), (0,0,0), 1)
        frame[:] = cv2.addWeighted(frame, 1.0, scan, 0.04, 0)

    # ─── BUCLE PRINCIPAL ─────────────────────

    def run(self):
        nombre = "FERIA FP - Contador de Dedos | DAW"
        cv2.namedWindow(nombre, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nombre, ANCHO_VENTANA, ALTO_VENTANA)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] No se puede leer frame.")
                break

            frame = cv2.flip(frame, 1)   # espejo
            t     = time.time()
            t_rel = t - self.t_inicio

            # FPS
            self.fps_real = 1.0 / max(t - self.t_prev, 1e-9)
            self.t_prev   = t

            # Procesar con MediaPipe (necesita RGB)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = self.hands.process(rgb)
            rgb.flags.writeable = True

            total_dedos = 0
            total_manos = 0

            if result.multi_hand_landmarks:
                total_manos = len(result.multi_hand_landmarks)
                for idx, (hand_lms, hand_info) in enumerate(
                    zip(result.multi_hand_landmarks, result.multi_handedness)
                ):
                    lado    = hand_info.classification[0].label  # 'Left' o 'Right'
                    lms     = hand_lms.landmark
                    n_ded   = contar_dedos_mano(lms, lado)
                    total_dedos += n_ded
                    self.dibujar_mano(frame, lms, lado, idx, n_ded, t_rel)

            # Suavizado
            n_ded_s = self.suavizar(self.historial_ded, total_dedos)
            n_man_s = self.suavizar(self.historial_man, total_manos)

            if n_ded_s > self.max_dedos: self.max_dedos = n_ded_s
            if n_man_s > self.max_manos: self.max_manos = n_man_s

            # HUD encima de todo
            self.dibujar_hud(frame, n_ded_s, n_man_s, t_rel)

            cv2.imshow(nombre, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            elif key in (ord('f'), ord('F')):
                self.pantalla_comp = not self.pantalla_comp
                prop = cv2.WND_PROP_FULLSCREEN
                modo = cv2.WINDOW_FULLSCREEN if self.pantalla_comp else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(nombre, prop, modo)
            elif key in (ord('r'), ord('R')):
                self.max_dedos = 0
                self.max_manos = 0
                self.historial_ded.clear()
                self.historial_man.clear()
                print("[INFO] Contadores reseteados.")

        self.cap.release()
        cv2.destroyAllWindows()
        print(f"\n[FIN] Máx. dedos en sesión: {self.max_dedos} | Máx. manos: {self.max_manos}")


# ──────────────────────────────────────────────
if __name__ == "__main__":
    app = DetectorDedosFeria()
    app.run()
