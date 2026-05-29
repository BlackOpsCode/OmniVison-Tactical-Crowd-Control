# config.py

# ====================================================================
# 🧠 SELECTORUL DE CREIER AI (HARDWARE PROFILES)
# Opțiuni disponibile: 
#   - "NANO"  -> [yolov8n] Viteză maximă, bun pentru telefoane / CPU / camere web aproape.
#   - "SMALL" -> [yolov8s] Echilibrat, viteză bună pe laptopuri normale.
#   - "MED"   -> [yolov8m] Profilul curent. Bun pentru mulțimi medii.
#   - "LARGE" -> [yolov8l] Recomandat pentru Shibuya! Vede detalii fine în fundal.
#   - "XTRA"  -> [yolov8x] Cel mai greu creier. Detecție maximă, dar cere GPU puternic.
# ====================================================================
AI_BRAIN_PROFILE = "SMALL"  # 👈 Schimbă DOAR aici litera dorită!

# 🎥 Sursa Media & Stream Settings
VIDEO_PATH = "footages/crowd1.mp4"
CAMERA_INDEX = 0
USE_CAMERA = False

# 🖥️ Dimensiuni Fereastră UI (Rezoluția ecranului tău)
WINDOW_WIDTH = 1920
WINDOW_HEIGHT = 1080

# ====================================================================
# ⚙️ AUTOMATIZAREA ALGORITMULUI DUPĂ HARDWARE
# ====================================================================
if AI_BRAIN_PROFILE == "NANO":
    MODEL_PATH = "yolov8n.pt"
    CONF_THRESHOLD = 0.35
    IOU_THRESHOLD = 0.45
    IMG_SIZE = 640
    FRAME_SKIP = 1       # Rulează fiecare cadru pentru că e super ușor

elif AI_BRAIN_PROFILE == "SMALL":
    MODEL_PATH = "yolov8s.pt"
    CONF_THRESHOLD = 0.30
    IOU_THRESHOLD = 0.50
    IMG_SIZE = 640
    FRAME_SKIP = 2       # Începem să stabilizăm FPS-ul

elif AI_BRAIN_PROFILE == "MED":
    MODEL_PATH = "yolov8m.pt"
    CONF_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.55
    IMG_SIZE = 640
    FRAME_SKIP = 2

elif AI_BRAIN_PROFILE == "LARGE":
    MODEL_PATH = "yolov8l.pt"
    CONF_THRESHOLD = 0.22  # Coborâm pragul pentru că modelul e deștept și nu dă rachete (false-positives)
    IOU_THRESHOLD = 0.60  # Ideal pentru oameni lipiți unii de alții
    IMG_SIZE = 800        # Forțăm rezoluție mai mare ca să deseneze clar fețele mici din Shibuya
    FRAME_SKIP = 3        # Sărim 3 cadre ca să ținem stream-ul fluid în timp ce placa video procesează modelul greu

elif AI_BRAIN_PROFILE == "XTRA":
    MODEL_PATH = "yolov8x.pt"
    CONF_THRESHOLD = 0.20
    IOU_THRESHOLD = 0.65
    IMG_SIZE = 960        # Rezoluție uriașă pentru analiză chirurgicală în fundal
    FRAME_SKIP = 4        # Sărim cadre agresiv ca să nu agațe interfața grafică