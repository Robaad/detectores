"""
╔══════════════════════════════════════════════════════╗
║   DETECTOR DE CARAS EN TIEMPO REAL - FERIA FP DAW   ║
║   Desarrollado con OpenCV + Python                   ║
╚══════════════════════════════════════════════════════╝

Requisitos:
    pip install opencv-python numpy

Uso:
    python detector_caras_feria.py

Teclas:
    Q / ESC → Salir
    F       → Pantalla completa / ventana
    R       → Resetear contador máximo
"""

import cv2
import numpy as np
import time
import sys
import os


# ──────────────────────────────────────────────
#  CONFIGURACIÓN
# ──────────────────────────────────────────────
CAMARA_ID       = 0          # 0 = webcam principal
ANCHO_VENTANA   = 1280
ALTO_VENTANA    = 720
ESCALA_DETECCION = 1.2       # scaleFactor de detectMultiScale
MIN_VECINOS     = 5          # minNeighbors (más alto = menos falsos positivos)
MIN_CARA_PX     = 60         # tamaño mínimo de cara en píxeles
FPS_OBJETIVO    = 30

# Colores BGR
COLOR_CAJA      = (0,   220, 255)   # cian neón
COLOR_CAJA2     = (50,  50,  255)   # azul
COLOR_TEXTO_N   = (0,   255, 180)   # verde neón
COLOR_FONDO_HUD = (10,   10,  10)   # casi negro
COLOR_ACENTO    = (255, 80,   0)    # naranja


# ──────────────────────────────────────────────
#  UTILIDADES DE DIBUJO
# ──────────────────────────────────────────────

def rect_redondeado(img, x1, y1, x2, y2, radio=18, color=(0,220,255), grosor=2):
    """Dibuja un rectángulo con esquinas redondeadas."""
    cv2.line(img,  (x1+radio, y1), (x2-radio, y1), color, grosor)
    cv2.line(img,  (x1+radio, y2), (x2-radio, y2), color, grosor)
    cv2.line(img,  (x1, y1+radio), (x1, y2-radio), color, grosor)
    cv2.line(img,  (x2, y1+radio), (x2, y2-radio), color, grosor)
    cv2.ellipse(img, (x1+radio, y1+radio), (radio, radio), 180,  0,  90, color, grosor)
    cv2.ellipse(img, (x2-radio, y1+radio), (radio, radio), 270,  0,  90, color, grosor)
    cv2.ellipse(img, (x1+radio, y2-radio), (radio, radio),  90,  0,  90, color, grosor)
    cv2.ellipse(img, (x2-radio, y2-radio), (radio, radio),   0,  0,  90, color, grosor)


def esquinas_cara(img, x, y, w, h, color, tam=20, grosor=3):
    """Dibuja solo las esquinas del bounding box (estilo hud)."""
    pts = [
        [(x, y+tam),      (x, y),      (x+tam, y)],
        [(x+w-tam, y),    (x+w, y),    (x+w, y+tam)],
        [(x, y+h-tam),    (x, y+h),    (x+h-tam+w-w, y+h)],   # fix typo
        [(x+w, y+h-tam),  (x+w, y+h),  (x+w-tam, y+h)],
    ]
    # Reescribir limpio
    cv2.line(img, (x,       y),        (x+tam,   y),       color, grosor)
    cv2.line(img, (x,       y),        (x,       y+tam),   color, grosor)
    cv2.line(img, (x+w,     y),        (x+w-tam, y),       color, grosor)
    cv2.line(img, (x+w,     y),        (x+w,     y+tam),   color, grosor)
    cv2.line(img, (x,       y+h),      (x+tam,   y+h),     color, grosor)
    cv2.line(img, (x,       y+h),      (x,       y+h-tam), color, grosor)
    cv2.line(img, (x+w,     y+h),      (x+w-tam, y+h),     color, grosor)
    cv2.line(img, (x+w,     y+h),      (x+w,     y+h-tam), color, grosor)


def texto_sombra(img, texto, pos, escala, color, grosor=2, sombra=(0,0,0)):
    """Texto con sombra para mejor legibilidad."""
    x, y = pos
    cv2.putText(img, texto, (x+2, y+2), cv2.FONT_HERSHEY_DUPLEX, escala, sombra, grosor+2, cv2.LINE_AA)
    cv2.putText(img, texto, (x,   y),   cv2.FONT_HERSHEY_DUPLEX, escala, color,  grosor,   cv2.LINE_AA)


def panel_hud(img, x, y, ancho, alto, alpha=0.55):
    """Panel semitransparente oscuro."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x+ancho, y+alto), (5, 5, 15), -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    rect_redondeado(img, x, y, x+ancho, y+alto, radio=10,
                    color=(40, 40, 80), grosor=1)


def pulso_color(t, c1, c2, velocidad=2.0):
    """Interpola entre dos colores en el tiempo."""
    f = (np.sin(t * velocidad) + 1) / 2
    return tuple(int(c1[i]*(1-f) + c2[i]*f) for i in range(3))


# ──────────────────────────────────────────────
#  CLASE PRINCIPAL
# ──────────────────────────────────────────────

class DetectorCarasFeria:

    def __init__(self):
        # Cargar clasificador Haar
        self.cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if not os.path.exists(self.cascade_path):
            print("[ERROR] No se encontró haarcascade_frontalface_default.xml")
            sys.exit(1)
        self.detector = cv2.CascadeClassifier(self.cascade_path)

        # Cámara
        self.cap = cv2.VideoCapture(CAMARA_ID)
        if not self.cap.isOpened():
            print(f"[ERROR] No se puede abrir la cámara {CAMARA_ID}")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  ANCHO_VENTANA)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_VENTANA)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_OBJETIVO)

        # Estado
        self.n_caras       = 0
        self.max_caras     = 0
        self.pantalla_comp = False
        self.t_inicio      = time.time()
        self.historial     = []     # últimas N detecciones para suavizar
        self.SUAVIZADO     = 5      # frames de media móvil

        # FPS
        self.fps_real      = 0
        self.t_frame_prev  = time.time()

        print("╔══════════════════════════════════╗")
        print("║  DETECTOR DE CARAS - FERIA FP    ║")
        print("╠══════════════════════════════════╣")
        print("║  Q / ESC  →  Salir               ║")
        print("║  F        →  Pantalla completa   ║")
        print("║  R        →  Reset máximo        ║")
        print("╚══════════════════════════════════╝")

    # ─── DETECCIÓN ───────────────────────────

    def detectar(self, frame):
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gris = cv2.equalizeHist(gris)
        caras = self.detector.detectMultiScale(
            gris,
            scaleFactor=ESCALA_DETECCION,
            minNeighbors=MIN_VECINOS,
            minSize=(MIN_CARA_PX, MIN_CARA_PX),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return caras if len(caras) > 0 else []

    def suavizar_conteo(self, n):
        self.historial.append(n)
        if len(self.historial) > self.SUAVIZADO:
            self.historial.pop(0)
        return int(round(sum(self.historial) / len(self.historial)))

    # ─── DIBUJO DE CARAS ─────────────────────

    def dibujar_caras(self, frame, caras, t):
        for i, (x, y, w, h) in enumerate(caras):
            # Color que pulsa suavemente por cara
            color_vivo = pulso_color(t + i*0.7, COLOR_CAJA, (0, 255, 120))

            # Relleno translúcido
            overlay = frame.copy()
            cv2.rectangle(overlay, (x, y), (x+w, y+h), color_vivo, -1)
            cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

            # Esquinas estilo HUD
            esquinas_cara(frame, x, y, w, h, color_vivo, tam=22, grosor=3)

            # Etiqueta "PERSONA N"
            label = f"PERSONA {i+1}"
            fs = 0.55
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
            lx = x + w//2 - tw//2
            ly = y - 10 if y > 30 else y + h + 22

            # Fondo etiqueta
            cv2.rectangle(frame, (lx-6, ly-th-4), (lx+tw+6, ly+4),
                          (10, 10, 20), -1)
            cv2.rectangle(frame, (lx-6, ly-th-4), (lx+tw+6, ly+4),
                          color_vivo, 1)
            texto_sombra(frame, label, (lx, ly), fs, color_vivo, grosor=1)

    # ─── HUD PRINCIPAL ───────────────────────

    def dibujar_hud(self, frame, n_suavizado, t):
        H, W = frame.shape[:2]
        t_elapsed = time.time() - self.t_inicio
        m, s = divmod(int(t_elapsed), 60)

        # ── Panel contador central (arriba) ──────────────────
        pw, ph = 340, 110
        px = W//2 - pw//2
        py = 12
        panel_hud(frame, px, py, pw, ph, alpha=0.7)

        # Número grande
        num_txt  = str(n_suavizado)
        color_n  = pulso_color(t, COLOR_TEXTO_N, (0, 200, 255), velocidad=1.5) if n_suavizado > 0 else (80, 80, 120)
        escala_n = 3.5 if n_suavizado < 10 else 2.8
        (nw, nh), _ = cv2.getTextSize(num_txt, cv2.FONT_HERSHEY_DUPLEX, escala_n, 3)
        texto_sombra(frame, num_txt, (px + pw//2 - nw//2, py + ph - 18), escala_n, color_n, grosor=3)

        # Etiqueta
        etq = "PERSONAS DETECTADAS"
        (ew, _), _ = cv2.getTextSize(etq, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
        texto_sombra(frame, etq, (px + pw//2 - ew//2, py+22), 0.5, (160,160,200), grosor=1)

        # ── Panel info lateral izquierdo ──────────────────
        panel_hud(frame, 10, 12, 190, 115, alpha=0.65)
        texto_sombra(frame, "1er DAW",      (22, 38),  0.55, (120,180,255))
        texto_sombra(frame, "FERIA FP",     (22, 62),  0.75, COLOR_ACENTO, grosor=2)
        texto_sombra(frame, f"MAX: {self.max_caras}", (22, 92), 0.65, (200,200,200))
        texto_sombra(frame, f"{m:02d}:{s:02d}",       (22, 115), 0.55, (100,200,100))

        # ── Panel FPS (abajo derecha) ─────────────────────
        fps_txt = f"FPS {self.fps_real:.0f}"
        texto_sombra(frame, fps_txt, (W-95, H-15), 0.45, (80,80,80), grosor=1)

        # ── Barra inferior de créditos ────────────────────
        cy = H - 38
        panel_hud(frame, 0, cy, W, 38, alpha=0.6)
        msg = "  Blasco Ibañez = Acosta't  •  Python + OpenCV  •  Detecció de cares en temps real  •  IA aplicada  "
        # Efecto scroll del texto
        vel   = 80   # px/s
        desp  = int((t_elapsed * vel) % (W + len(msg)*9)) 
        texto_sombra(frame, msg, (W - desp + 20, cy+26), 0.5, (100, 200, 255), grosor=1)

        # ── Mensaje de bienvenida si no hay nadie ─────────────────
        if n_suavizado == 0:
            bw_txt = "ACOSTA'T I SALUDA!"
            (bw, bh), _ = cv2.getTextSize(bw_txt, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)
            bx = W//2 - bw//2
            by = H//2
            alpha_blink = (np.sin(t * 2.5) + 1) / 2
            color_blink = tuple(int(c * alpha_blink) for c in (0, 255, 180))
            texto_sombra(frame, bw_txt, (bx, by), 1.4, color_blink, grosor=2)

        # ── Efecto: líneas de scan sutiles ───────────────────
        for yy in range(0, H, 4):
            cv2.line(frame, (0, yy), (W, yy), (0, 0, 0), 1)
        # Viñeta
        vignette = np.zeros_like(frame, dtype=np.uint8)
        for i in range(80):
            alpha_v = int(180 * (1 - i/80)**2)
            cv2.rectangle(vignette, (i, i), (W-i, H-i), (0,0,0), 1)
        frame[:] = cv2.addWeighted(frame, 1.0, vignette, 0.003, 0)

    # ─── BUCLE PRINCIPAL ─────────────────────

    def run(self):
        nombre_ventana = "FIRA FP - Detector de Cares | DAW"
        cv2.namedWindow(nombre_ventana, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nombre_ventana, ANCHO_VENTANA, ALTO_VENTANA)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] No se puede leer frame de la cámara.")
                break

            # Voltear horizontalmente (efecto espejo natural)
            frame = cv2.flip(frame, 1)

            t = time.time()

            # FPS
            self.fps_real = 1.0 / max(t - self.t_frame_prev, 1e-9)
            self.t_frame_prev = t
            t_rel = t - self.t_inicio

            # Detección
            caras = self.detectar(frame)
            n_raw = len(caras)
            n_suavizado = self.suavizar_conteo(n_raw)

            if n_suavizado > self.max_caras:
                self.max_caras = n_suavizado

            # Dibujar
            self.dibujar_caras(frame, caras, t_rel)
            self.dibujar_hud(frame, n_suavizado, t_rel)

            cv2.imshow(nombre_ventana, frame)

            # Teclas
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):   # Q o ESC
                break
            elif key in (ord('f'), ord('F')):
                self.pantalla_comp = not self.pantalla_comp
                prop = cv2.WND_PROP_FULLSCREEN
                modo = cv2.WINDOW_FULLSCREEN if self.pantalla_comp else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(nombre_ventana, prop, modo)
            elif key in (ord('r'), ord('R')):
                self.max_caras = 0
                self.historial = []
                print("[INFO] Contador máximo reseteado.")

        self.cap.release()
        cv2.destroyAllWindows()
        print(f"\n[FIN] Màxim de persones detectades en sessió: {self.max_caras}")


# ──────────────────────────────────────────────
#  PUNTO DE ENTRADA
# ──────────────────────────────────────────────

if __name__ == "__main__":
    app = DetectorCarasFeria()
    app.run()
