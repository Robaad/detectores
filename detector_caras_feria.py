"""
╔══════════════════════════════════════════════════════╗
║   DETECTOR DE CARES EN TEMPS REAL - FIRA FP DAW     ║
║   Desenvolupat amb OpenCV + Pillow + Python          ║
╚══════════════════════════════════════════════════════╝

Requisits:
    pip install opencv-python numpy pillow

Ús:
    python detector_caras_feria.py

Tecles:
    Q / ESC → Eixir
    F       → Pantalla completa / finestra
    R       → Reiniciar comptador màxim
"""

import cv2
import numpy as np
import time
import sys
import os
from PIL import ImageFont, ImageDraw, Image


# ──────────────────────────────────────────────
#  CONFIGURACIÓ
# ──────────────────────────────────────────────
CAMARA_ID        = 0
ANCHO_VENTANA    = 1280
ALTO_VENTANA     = 720
ESCALA_DETECCIO  = 1.2
MIN_VEINS        = 5
MIN_CARA_PX      = 60
FPS_OBJECTIU     = 30

# Colors BGR (OpenCV)
COLOR_CAIXA      = (0,   220, 255)
COLOR_TEXTO_N    = (0,   255, 180)
COLOR_ACCENT     = (255,  80,   0)

def bgr2rgb(c): return (c[2], c[1], c[0])


# ──────────────────────────────────────────────
#  GESTIÓ DE FONTS UNICODE (Pillow)
# ──────────────────────────────────────────────

def carregar_font(mida):
    candidats = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidats:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, mida)
            except Exception:
                continue
    print("[AVIS] No s'ha trobat cap font TrueType. Els accents podrien no mostrar-se.")
    return ImageFont.load_default()

_cache_fonts = {}
def font(mida):
    if mida not in _cache_fonts:
        _cache_fonts[mida] = carregar_font(mida)
    return _cache_fonts[mida]


def text_unicode(img_cv, text, pos, mida, color_bgr, sombra=True):
    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(img_pil)
    f       = font(mida)
    bbox    = draw.textbbox((0, 0), text, font=f)
    tw      = bbox[2] - bbox[0]
    th      = bbox[3] - bbox[1]
    x, y    = pos
    color_rgb = bgr2rgb(color_bgr)
    if sombra:
        draw.text((x+2, y+2), text, font=f, fill=(0, 0, 0))
    draw.text((x, y), text, font=f, fill=color_rgb)
    img_cv[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return tw, th


def text_mida(text, mida):
    img_tmp = Image.new("RGB", (1, 1))
    draw    = ImageDraw.Draw(img_tmp)
    bbox    = draw.textbbox((0, 0), text, font=font(mida))
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


# ──────────────────────────────────────────────
#  UTILITATS DE DIBUIX
# ──────────────────────────────────────────────

def rect_arrodonit(img, x1, y1, x2, y2, radi=18, color=(0,220,255), gruix=2):
    cv2.line(img,  (x1+radi, y1), (x2-radi, y1), color, gruix)
    cv2.line(img,  (x1+radi, y2), (x2-radi, y2), color, gruix)
    cv2.line(img,  (x1, y1+radi), (x1, y2-radi), color, gruix)
    cv2.line(img,  (x2, y1+radi), (x2, y2-radi), color, gruix)
    cv2.ellipse(img, (x1+radi, y1+radi), (radi, radi), 180,  0, 90, color, gruix)
    cv2.ellipse(img, (x2-radi, y1+radi), (radi, radi), 270,  0, 90, color, gruix)
    cv2.ellipse(img, (x1+radi, y2-radi), (radi, radi),  90,  0, 90, color, gruix)
    cv2.ellipse(img, (x2-radi, y2-radi), (radi, radi),   0,  0, 90, color, gruix)


def cantonades_hud(img, x, y, w, h, color, tam=20, gruix=3):
    cv2.line(img, (x,   y),   (x+tam, y),     color, gruix)
    cv2.line(img, (x,   y),   (x,     y+tam), color, gruix)
    cv2.line(img, (x+w, y),   (x+w-tam, y),   color, gruix)
    cv2.line(img, (x+w, y),   (x+w,   y+tam), color, gruix)
    cv2.line(img, (x,   y+h), (x+tam, y+h),   color, gruix)
    cv2.line(img, (x,   y+h), (x,   y+h-tam), color, gruix)
    cv2.line(img, (x+w, y+h), (x+w-tam, y+h), color, gruix)
    cv2.line(img, (x+w, y+h), (x+w, y+h-tam), color, gruix)


def panel_hud(img, x, y, ample, alt, alpha=0.55):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x+ample, y+alt), (5, 5, 15), -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    rect_arrodonit(img, x, y, x+ample, y+alt, radi=10, color=(40, 40, 80), gruix=1)


def pols_color(t, c1, c2, velocitat=2.0):
    f = (np.sin(t * velocitat) + 1) / 2
    return tuple(int(c1[i]*(1-f) + c2[i]*f) for i in range(3))


# ──────────────────────────────────────────────
#  CLASSE PRINCIPAL
# ──────────────────────────────────────────────

class DetectorCaresFira:

    def __init__(self):
        self.cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if not os.path.exists(self.cascade_path):
            print("[ERROR] No s'ha trobat haarcascade_frontalface_default.xml")
            sys.exit(1)
        self.detector = cv2.CascadeClassifier(self.cascade_path)

        self.cap = cv2.VideoCapture(CAMARA_ID)
        if not self.cap.isOpened():
            print(f"[ERROR] No es pot obrir la camara {CAMARA_ID}")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  ANCHO_VENTANA)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_VENTANA)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_OBJECTIU)

        self.max_cares     = 0
        self.pantalla_comp = False
        self.t_inici       = time.time()
        self.historial     = []
        self.SUAVITZAT     = 5
        self.fps_real      = 0
        self.t_frame_prev  = time.time()

        # Precalentar fonts
        for mida in [17, 18, 20, 22, 26, 30, 52, 88]:
            font(mida)

        print("Detector de Cares - Fira FP")
        print("Q/ESC=Eixir  F=Pantalla completa  R=Reinicia")

    def detectar(self, frame):
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gris = cv2.equalizeHist(gris)
        cares = self.detector.detectMultiScale(
            gris,
            scaleFactor=ESCALA_DETECCIO,
            minNeighbors=MIN_VEINS,
            minSize=(MIN_CARA_PX, MIN_CARA_PX),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return cares if len(cares) > 0 else []

    def suavitzar(self, n):
        self.historial.append(n)
        if len(self.historial) > self.SUAVITZAT:
            self.historial.pop(0)
        return int(round(sum(self.historial) / len(self.historial)))

    def dibuixar_cares(self, frame, cares, t):
        for i, (x, y, w, h) in enumerate(cares):
            color_viu = pols_color(t + i*0.7, COLOR_CAIXA, (0, 255, 120))
            overlay   = frame.copy()
            cv2.rectangle(overlay, (x, y), (x+w, y+h), color_viu, -1)
            cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)
            cantonades_hud(frame, x, y, w, h, color_viu, tam=22, gruix=3)

            label    = f"PERSONA {i+1}"
            tw, th   = text_mida(label, 18)
            lx       = x + w//2 - tw//2
            ly       = (y - th - 12) if y > th + 20 else (y + h + 8)
            cv2.rectangle(frame, (lx-6, ly-4), (lx+tw+6, ly+th+4), (10, 10, 20), -1)
            cv2.rectangle(frame, (lx-6, ly-4), (lx+tw+6, ly+th+4), color_viu, 1)
            text_unicode(frame, label, (lx, ly), 18, color_viu)

    def dibuixar_hud(self, frame, n_suavitzat, t):
        H, W      = frame.shape[:2]
        t_elapsed = time.time() - self.t_inici
        m, s      = divmod(int(t_elapsed), 60)

        # ── Panel comptador central ───────────────────────────
        pw, ph = 360, 125
        px     = W//2 - pw//2
        py     = 12
        panel_hud(frame, px, py, pw, ph, alpha=0.72)

        subtit   = "PERSONES DETECTADES"
        tw_s, _  = text_mida(subtit, 20)
        text_unicode(frame, subtit, (px + pw//2 - tw_s//2, py + 10), 20, (160, 160, 210))

        num_txt  = str(n_suavitzat)
        color_n  = pols_color(t, COLOR_TEXTO_N, (0, 200, 255), velocitat=1.5) \
                   if n_suavitzat > 0 else (80, 80, 120)
        tw_n, th_n = text_mida(num_txt, 88)
        text_unicode(frame, num_txt,
                     (px + pw//2 - tw_n//2, py + ph - th_n - 6),
                     88, color_n)

        # ── Panel lateral esquerra ────────────────────────────
        panel_hud(frame, 10, 12, 210, 122, alpha=0.68)
        text_unicode(frame, "DAW",  (22, 16),  22, (120, 180, 255))
        text_unicode(frame, "FIRA FP", (22, 46),  30, COLOR_ACCENT)
        text_unicode(frame, f"MAX: {self.max_cares}", (22, 84),  22, (200, 200, 200))
        text_unicode(frame, f"{m:02d}:{s:02d}",        (22, 108), 20, (100, 200, 100))

        # ── FPS baix dreta ────────────────────────────────────
        fps_txt    = f"FPS {self.fps_real:.0f}"
        tw_f, th_f = text_mida(fps_txt, 17)
        text_unicode(frame, fps_txt, (W - tw_f - 10, H - th_f - 44),
                     17, (70, 70, 70), sombra=False)

        # ── Missatge si no hi ha ningú ────────────────────────
        if n_suavitzat == 0:
            msg      = "APROPA'T I SALUDA!"
            tw_m, th_m = text_mida(msg, 52)
            alpha_b  = (np.sin(t * 2.5) + 1) / 2
            cb       = tuple(int(c * alpha_b) for c in (0, 255, 180))
            text_unicode(frame, msg, (W//2 - tw_m//2, H//2 - th_m//2), 52, cb)

        # ── Barra inferior amb ticker ─────────────────────────
        cy = H - 42
        panel_hud(frame, 0, cy, W, 42, alpha=0.65)
        ticker   = ("  IES Blasco Iba\u00F1ez = Apropa't  \u2022  Python + OpenCV  \u2022  "
                    "Detecci\u00f3 de cares en temps real  \u2022  "
                    "IA aplicada  \u2022  DAW  \u2022  Fira FP  ")
        tw_t, th_t = text_mida(ticker, 20)
        vel      = 80
        desp     = int((t_elapsed * vel) % (W + tw_t))
        text_unicode(frame, ticker,
                     (W - desp + 10, cy + (42 - th_t) // 2),
                     20, (100, 200, 255))

        # ── Línies de scan ────────────────────────────────────
        for yy in range(0, H, 4):
            cv2.line(frame, (0, yy), (W, yy), (0, 0, 0), 1)

    def run(self):
        nom = "FIRA FP - Detector de Cares | DAW"
        cv2.namedWindow(nom, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nom, ANCHO_VENTANA, ALTO_VENTANA)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] No es pot llegir el frame de la camara.")
                break

            frame = cv2.flip(frame, 1)
            t     = time.time()
            t_rel = t - self.t_inici

            self.fps_real     = 1.0 / max(t - self.t_frame_prev, 1e-9)
            self.t_frame_prev = t

            cares       = self.detectar(frame)
            n_suavitzat = self.suavitzar(len(cares))

            if n_suavitzat > self.max_cares:
                self.max_cares = n_suavitzat

            self.dibuixar_cares(frame, cares, t_rel)
            self.dibuixar_hud(frame, n_suavitzat, t_rel)

            cv2.imshow(nom, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            elif key in (ord('f'), ord('F')):
                self.pantalla_comp = not self.pantalla_comp
                prop = cv2.WND_PROP_FULLSCREEN
                modo = cv2.WINDOW_FULLSCREEN if self.pantalla_comp else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(nom, prop, modo)
            elif key in (ord('r'), ord('R')):
                self.max_cares = 0
                self.historial = []
                print("[INFO] Comptador maxim reiniciat.")

        self.cap.release()
        cv2.destroyAllWindows()
        print(f"\n[FI] Maxim de persones detectades: {self.max_cares}")


if __name__ == "__main__":
    app = DetectorCaresFira()
    app.run()
