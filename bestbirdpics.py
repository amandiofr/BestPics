"""BestBirdPics - sélectionne les meilleures photos d'oiseaux d'un répertoire.

Usage :
    python bestbirdpics.py <dossier> [options]
    python bestbirdpics.py            (ouvre une fenêtre pour choisir le dossier,
                                   et demande s'il faut aussi traiter les sous-dossiers)

Pour chaque photo (RAW ou JPEG) :
  - détection et détourage de l'oiseau (YOLO segmentation)
  - netteté mesurée sur l'oiseau, comparée au fond (détachement)
  - taille de l'oiseau dans l'image (proximité)
  - pose / œil visible, absence de branches devant, qualité générale (CLIP)
Puis regroupement des rafales / photos qui se ressemblent : on garde la meilleure.
Les fichiers retenus (RAW + JPEG jumeau + .xmp) sont copiés dans <dossier>/BestBirdPics,
avec un rapport HTML (rapport.html) qui explique chaque choix.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")

RAW_EXTS = {".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".orf", ".rw2",
            ".raf", ".dng", ".pef", ".srw", ".x3f", ".3fr", ".iiq", ".rwl", ".erf", ".mef"}
JPG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
SIDECAR_EXTS = {".xmp", ".pp3", ".dop"}
OUT_DIR = "BestBirdPics"
OUT_DIRS_ALL = {OUT_DIR, "BestPics"}   # « BestPics » : nom des dossiers de sortie avant le renommage
CACHE_NAME = ".bestbirdpics_cache.json"
MANIFEST_NAME = ".bestbirdpics_manifest.json"
ANALYSIS_MAX = 2400          # côté long max de l'image analysée
CACHE_VERSION = 8

# Poids du score final (somme = 1)
WEIGHTS = {"nettete": 0.32, "pose": 0.28, "taille": 0.17, "degage": 0.05, "detache": 0.10, "qualite": 0.08}

# Invites CLIP : paires (oui, non). Chaque critère = moyenne des P(oui) de ses paires.
# Les paires simples sont bien plus fiables qu'une longue liste mise en concurrence
# (testé sur de vraies photos : pigeons à contre-jour, oiseaux de dos, endormis, cachés).
PROMPTS = {
    "pose": [
        ("a bird with its head and face visible in profile", "a bird with its head hidden or facing away"),
        ("a bird with a visible eye", "a bird whose eye cannot be seen"),
        ("a bird with its head up", "a bird sleeping with its head tucked into its feathers"),
    ],
    "degage": [
        ("a bird with nothing in front of it", "a bird with a branch crossing in front of its body"),
        ("a bird in clear view", "a bird partly hidden behind leaves, twigs or grass"),
    ],
    "qualite": [
        ("a sharp photo of a bird", "a blurry photo of a bird"),
        ("a well exposed photo of a bird", "a dark backlit silhouette of a bird"),
    ],
    "oiseau": [
        ("a photo of a bird", "a photo of a landscape with no bird"),
    ],
}


# --------------------------------------------------------------------------- langue
def _system_lang() -> str:
    """'fr' si l'interface de Windows est en français, sinon 'en'."""
    env = os.environ.get("BESTPICS_LANG", "").lower()[:2]
    if env in ("fr", "en"):
        return env
    try:
        import ctypes
        langid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
        return "fr" if (langid & 0x3FF) == 0x0C else "en"
    except Exception:
        pass
    try:
        import locale
        loc = locale.getlocale()[0] or ""
        return "fr" if loc.lower().startswith("fr") else "en"
    except Exception:
        return "en"


LANG = _system_lang()

MSG = {
    "fr": {
        "loading": "Chargement de {what} ({name})...",
        "models_ready": "Modèles prêts.",
        "err_read": "erreur de lecture : {e}",
        "no_bird": "pas d'oiseau détecté",
        "w_blurry": "floue",
        "w_pose": "tête tournée / œil peu visible",
        "w_far": "oiseau trop loin",
        "w_obstacle": "obstacle devant (branches)",
        "w_background": "se détache mal du fond",
        "w_cut": "oiseau coupé par le cadre",
        "w_clipped": "plumage surexposé",
        "w_low": "score trop bas",
        "r_score": "score {s} < {m} : {w}",
        "r_dup": "ressemble à {f} (meilleure : {s})",
        "r_max": "limite de {n} photos atteinte",
        "r_kept": "retenue",
        "csv_head": ["fichier", "retenue", "score", "groupe", "nettete", "pose", "proximite", "degage",
                     "detache", "qualite", "raison"],
        "yes": "oui", "no": "non",
        "labels": {"nettete": "Netteté", "pose": "Pose / œil", "taille": "Proximité", "degage": "Dégagé",
                   "detache": "Détachement", "qualite": "Qualité"},
        "burst_title": "Rafale / scène — {n} photos",
        "p_kept": ("{n} photo retenue", "{n} photos retenues"),
        "p_files": ("{n} fichier copié", "{n} fichiers copiés"),
        "p_scenes": ("{n} scène", "{n} scènes"),
        "report_stat": "{kp} sur {n} · {sc} · seuil {m} · analyse {t} min",
        "only_kept": "Seulement les retenues",
        "report_file": "rapport", "summary_file": "sommaire",
        "more": "… et {n} autres",
        "dlg_has": "« {name} » contient {np}.",
        "dlg_also_1": "1 sous-dossier contient aussi des photos ({np}) :",
        "dlg_also_n": "{n} sous-dossiers contiennent aussi des photos ({np}) :",
        "dlg_none_1": "« {name} » ne contient pas de photo directement, mais 1 sous-dossier en contient ({np}) :",
        "dlg_none_n": "« {name} » ne contient pas de photo directement, mais {n} sous-dossiers en contiennent ({np}) :",
        "dlg_own": "Chaque dossier traité aura son propre sous-dossier BestBirdPics.",
        "btn_all": "Ce dossier et ses sous-dossiers", "btn_this": "Seulement ce dossier",
        "btn_subs": "Traiter les sous-dossiers", "btn_other": "Choisir un autre dossier", "btn_cancel": "Annuler",
        "pick_title": "BestBirdPics – choisir le dossier de photos",
        "searching": "Recherche des photos dans {f}...",
        "no_photo_dlg": "Aucune photo dans « {name} », ni dans ses sous-dossiers.\n\nChoisissez un autre dossier.",
        "folder_head": "=== {f} : {np}",
        "st_err": "ERREUR {e}", "st_bird": "oiseau", "st_nobird": "pas d'oiseau",
        "progress": "[{i}/{n}] {f} – {st} ({s:.1f}s, reste ~{m:.0f} min)",
        "cached": "Analyse déjà en cache, notation seule.",
        "kept_summary": "{kp} sur {n} ({fc} dans {d}) :",
        "report_at": "Rapport : {p}",
        "sum_title": "sommaire",
        "sum_text": "{kp} sur {n}, dans {f} dossiers. Cliquez sur un dossier pour voir son rapport.",
        "sum_cols": ("Dossier", "Retenues", "Photos"),
        "done_multi": "Terminé : {kp} sur {n}, dans {f} dossiers.",
        "summary_at": "Sommaire : {p}",
        "not_found": "Dossier introuvable : {f}",
        "subs_ignored": "({n} sous-dossier(s) avec des photos ignoré(s) : ajoutez --sous-dossiers pour les traiter)",
        "no_photos": "Aucune photo trouvée.",
        "no_folder": "Aucun dossier choisi.",
        "h_desc": "Sélectionne les meilleures photos d'oiseaux d'un dossier.",
        "h_folder": "dossier contenant les photos (sinon une fenêtre le demande)",
        "h_sub": "traite aussi les sous-dossiers (chacun séparément)",
        "h_min": "score minimal pour être retenue (0-100, défaut 55)",
        "h_max": "nombre maximum de photos retenues par dossier (0 = pas de limite)",
        "h_bgap": "écart max (s) entre deux photos d'une rafale",
        "h_bsim": "ressemblance min pour une rafale (0-1)",
        "h_sgap": "écart max (s) pour une même scène",
        "h_ssim": "ressemblance min pour une même scène (0-1)",
        "h_clip": "modèle CLIP open_clip nom:pretrained",
        "h_yolo": "modèle YOLO de segmentation",
        "h_re": "ignore le cache et réanalyse tout",
        "h_dry": "n'écrit/copie rien, affiche seulement",
        "h_noopen": "n'ouvre pas le rapport à la fin",
        "h_dl": "télécharge les modèles d'IA puis quitte",
        "h_lang": "langue des messages (par défaut celle de Windows)",
    },
    "en": {
        "loading": "Loading {what} ({name})...",
        "models_ready": "Models ready.",
        "err_read": "read error: {e}",
        "no_bird": "no bird detected",
        "w_blurry": "blurry",
        "w_pose": "head turned / eye hardly visible",
        "w_far": "bird too far away",
        "w_obstacle": "something in front (branches)",
        "w_background": "does not stand out from the background",
        "w_cut": "bird cut off by the frame",
        "w_clipped": "overexposed plumage",
        "w_low": "score too low",
        "r_score": "score {s} < {m}: {w}",
        "r_dup": "similar to {f} (better: {s})",
        "r_max": "limit of {n} photos reached",
        "r_kept": "kept",
        "csv_head": ["file", "kept", "score", "group", "sharpness", "pose", "closeness", "clear_view",
                     "stands_out", "quality", "reason"],
        "yes": "yes", "no": "no",
        "labels": {"nettete": "Sharpness", "pose": "Pose / eye", "taille": "Closeness", "degage": "Clear view",
                   "detache": "Stands out", "qualite": "Quality"},
        "burst_title": "Burst / scene — {n} photos",
        "p_kept": ("{n} photo kept", "{n} photos kept"),
        "p_files": ("{n} file copied", "{n} files copied"),
        "p_scenes": ("{n} scene", "{n} scenes"),
        "report_stat": "{kp} out of {n} · {sc} · threshold {m} · analysis {t} min",
        "only_kept": "Kept photos only",
        "report_file": "report", "summary_file": "summary",
        "more": "… and {n} more",
        "dlg_has": "“{name}” contains {np}.",
        "dlg_also_1": "1 sub-folder also contains photos ({np}):",
        "dlg_also_n": "{n} sub-folders also contain photos ({np}):",
        "dlg_none_1": "“{name}” contains no photos itself, but 1 sub-folder does ({np}):",
        "dlg_none_n": "“{name}” contains no photos itself, but {n} sub-folders do ({np}):",
        "dlg_own": "Each folder processed will get its own BestBirdPics sub-folder.",
        "btn_all": "This folder and its sub-folders", "btn_this": "This folder only",
        "btn_subs": "Process the sub-folders", "btn_other": "Pick another folder", "btn_cancel": "Cancel",
        "pick_title": "BestBirdPics – pick the photo folder",
        "searching": "Looking for photos in {f}...",
        "no_photo_dlg": "No photos in “{name}”, nor in its sub-folders.\n\nPlease pick another folder.",
        "folder_head": "=== {f}: {np}",
        "st_err": "ERROR {e}", "st_bird": "bird", "st_nobird": "no bird",
        "progress": "[{i}/{n}] {f} – {st} ({s:.1f}s, ~{m:.0f} min left)",
        "cached": "Analysis already cached, scoring only.",
        "kept_summary": "{kp} out of {n} ({fc} to {d}):",
        "report_at": "Report: {p}",
        "sum_title": "summary",
        "sum_text": "{kp} out of {n}, in {f} folders. Click a folder to see its report.",
        "sum_cols": ("Folder", "Kept", "Photos"),
        "done_multi": "Done: {kp} out of {n}, in {f} folders.",
        "summary_at": "Summary: {p}",
        "not_found": "Folder not found: {f}",
        "subs_ignored": "({n} sub-folder(s) with photos skipped: add --subfolders to process them)",
        "no_photos": "No photos found.",
        "no_folder": "No folder chosen.",
        "h_desc": "Picks the best bird photos from a folder.",
        "h_folder": "folder containing the photos (otherwise a window asks for it)",
        "h_sub": "also process the sub-folders (each one separately)",
        "h_min": "minimum score to keep a photo (0-100, default 55)",
        "h_max": "maximum number of photos kept per folder (0 = no limit)",
        "h_bgap": "max gap (s) between two photos of a burst",
        "h_bsim": "min likeness for a burst (0-1)",
        "h_sgap": "max gap (s) for the same scene",
        "h_ssim": "min likeness for the same scene (0-1)",
        "h_clip": "open_clip CLIP model name:pretrained",
        "h_yolo": "YOLO segmentation model",
        "h_re": "ignore the cache and analyse everything again",
        "h_dry": "write/copy nothing, only show",
        "h_noopen": "do not open the report at the end",
        "h_dl": "download the AI models and quit",
        "h_lang": "language of the messages (default: Windows language)",
    },
}


def t(key: str, **kw):
    v = MSG[LANG][key]
    return v.format(**kw) if kw and isinstance(v, str) else v


def _n(c: int) -> str:
    return f"{c} photo" if c == 1 else f"{c} photos"


def tp(key: str, n: int) -> str:
    """Texte au singulier ou au pluriel selon n."""
    one, many = MSG[LANG][key]
    return (one if n == 1 else many).format(n=n)


# --------------------------------------------------------------------------- utilitaires
def log(msg: str) -> None:
    print(msg, flush=True)


@dataclass
class Shot:
    """Une prise de vue (peut regrouper un RAW, un JPEG jumeau et un .xmp)."""
    key: str                       # nom de base (sans extension)
    files: list[str] = field(default_factory=list)
    source: str = ""               # fichier utilisé pour l'analyse
    taken: float = 0.0             # horodatage (s)
    width: int = 0
    height: int = 0
    bird: bool = False
    bird_conf: float = 0.0
    bbox: list[float] = field(default_factory=list)   # x1,y1,x2,y2 relatifs
    area: float = 0.0              # surface relative de la boîte
    edges: int = 0                 # nb de bords d'image touchés par l'oiseau
    sharp_raw: float = 0.0         # netteté brute de l'oiseau (échelle absolue)
    sharp_norm: float = 0.0        # netteté corrigée du contraste (pour départager une rafale)
    bg_ratio: float = 0.0          # netteté oiseau / netteté fond
    color_sep: float = 0.0         # écart de couleur oiseau / entourage
    clipped: float = 0.0           # part de pixels brûlés sur l'oiseau
    p_pose: float = 0.0
    p_degage: float = 0.0
    p_qualite: float = 0.0
    p_oiseau: float = 0.0
    emb_full: list[float] = field(default_factory=list)
    emb_crop: list[float] = field(default_factory=list)
    thumb: str = ""                # miniature base64 pour le rapport
    error: str = ""
    # calculés à la notation
    scores: dict = field(default_factory=dict)
    score: float = 0.0
    kept: bool = False
    reason: str = ""
    group: int = 0


def find_shots(folder: Path) -> list[Shot]:
    by_key: dict[str, Shot] = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in RAW_EXTS | JPG_EXTS | SIDECAR_EXTS:
            continue
        key = p.stem.lower()
        shot = by_key.setdefault(key, Shot(key=key))
        shot.files.append(p.name)
    shots = []
    for s in by_key.values():
        exts = {Path(f).suffix.lower(): f for f in s.files}
        jpg = next((exts[e] for e in exts if e in JPG_EXTS), None)
        raw = next((exts[e] for e in exts if e in RAW_EXTS), None)
        if not (jpg or raw):
            continue  # .xmp orphelin
        s.source = jpg or raw   # un JPEG jumeau est plus rapide à lire que le RAW
        shots.append(s)
    return shots


def load_image(path: Path):
    """Retourne une image PIL RGB orientée (aperçu intégré pour les RAW)."""
    from PIL import Image, ImageOps
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            flip = raw.sizes.flip
            img = None
            try:
                th = raw.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    img = Image.open(io.BytesIO(th.data))
                    has_orient = img.getexif().get(0x0112, 1) != 1
                    img = ImageOps.exif_transpose(img) if has_orient else img
                    img = img.convert("RGB")
                    if not has_orient:
                        img = _apply_flip(img, flip)
                elif th.format == rawpy.ThumbFormat.BITMAP:
                    img = _apply_flip(Image.fromarray(th.data).convert("RGB"), flip)
            except Exception:
                img = None
            if img is None or max(img.size) < 1000:
                rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False)
                img = Image.fromarray(rgb)   # postprocess applique déjà l'orientation
    else:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img).convert("RGB")
    return img   # pleine résolution : analyse() réduit elle-même ce qu'il faut


def _apply_flip(img, flip: int):
    from PIL import Image
    if flip == 3:
        return img.transpose(Image.ROTATE_180)
    if flip == 5:
        return img.transpose(Image.ROTATE_90)
    if flip == 6:
        return img.transpose(Image.ROTATE_270)
    return img


def _cr3_time(p: Path) -> float | None:
    """Date de prise de vue d'un CR3 (Canon) : exifread ne lit pas ce format.
    Les blocs EXIF sont dans les boîtes CMT2 (EXIF) et CMT1 (IFD0) au début du fichier."""
    from PIL import Image
    with open(p, "rb") as f:
        data = f.read(1 << 20)
    for box, tag in ((b"CMT2", 0x9003), (b"CMT1", 0x0132)):
        i = data.find(box)
        if i < 4:
            continue
        size = int.from_bytes(data[i - 4:i], "big")
        ex = Image.Exif()
        ex.load(b"Exif\x00\x00" + data[i + 4:i - 4 + size])
        dt = ex.get(tag)
        if dt:
            t0 = datetime.strptime(str(dt).strip("\x00 "), "%Y:%m:%d %H:%M:%S").timestamp()
            sub = str(ex.get(0x9291, "")).strip("\x00 ") if tag == 0x9003 else ""
            if sub.isdigit():
                t0 += int(sub) / (10 ** len(sub))
            return t0
    return None


def capture_time(folder: Path, shot: Shot) -> float:
    """Date de prise de vue EXIF (avec sous-secondes), sinon date du fichier."""
    import exifread
    import logging
    logging.getLogger("exifread").setLevel(logging.CRITICAL)
    for name in shot.files:
        p = folder / name
        if p.suffix.lower() in SIDECAR_EXTS:
            continue
        if p.suffix.lower() == ".cr3":
            try:
                v = _cr3_time(p)
                if v:
                    return v
            except Exception:
                pass
            continue
        try:
            with open(p, "rb") as f:
                tags = exifread.process_file(f, details=False, stop_tag="SubSecTimeOriginal")
            dt = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
            if dt:
                t = datetime.strptime(str(dt).strip(), "%Y:%m:%d %H:%M:%S").timestamp()
                sub = tags.get("EXIF SubSecTimeOriginal")
                if sub:
                    s = str(sub).strip()
                    if s.isdigit():
                        t += int(s) / (10 ** len(s))
                return t
        except Exception:
            pass
    return min((folder / f).stat().st_mtime for f in shot.files)


# --------------------------------------------------------------------------- modèles
class Models:
    def __init__(self, clip_model: str, clip_pretrained: str, yolo_model: str):
        import torch
        import open_clip
        from ultralytics import YOLO
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.torch = torch
        model_dir = Path(__file__).with_name("models")
        model_dir.mkdir(exist_ok=True)
        log(t("loading", what="YOLO", name=yolo_model))
        self.yolo = YOLO(str(model_dir / yolo_model) if (model_dir / yolo_model).exists() else yolo_model)
        if not (model_dir / yolo_model).exists() and Path(yolo_model).exists():
            shutil.move(yolo_model, model_dir / yolo_model)
        log(t("loading", what="CLIP", name=f"{clip_model} / {clip_pretrained}"))
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained, cache_dir=str(model_dir / "clip"))
        self.clip.eval()
        tok = open_clip.get_tokenizer(clip_model)
        self.text = {}
        with torch.no_grad():
            for k, pairs in PROMPTS.items():
                te = self.clip.encode_text(tok([s for pair in pairs for s in pair]))
                self.text[k] = te / te.norm(dim=-1, keepdim=True)

    def embed(self, pil_imgs):
        with self.torch.no_grad():
            x = self.torch.stack([self.preprocess(im) for im in pil_imgs])
            e = self.clip.encode_image(x)
            return e / e.norm(dim=-1, keepdim=True)

    def prob(self, emb, key: str) -> float:
        """Moyenne, sur les paires du critère, de la probabilité de la phrase « oui »."""
        logits = (100.0 * emb @ self.text[key].T)[0].reshape(-1, 2)
        return float(logits.softmax(dim=-1)[:, 0].mean())


# --------------------------------------------------------------------------- analyse
def analyse(folder: Path, shot: Shot, m: Models) -> None:
    import cv2
    from PIL import Image
    full = load_image(folder / shot.source)
    img = full
    if max(full.size) > ANALYSIS_MAX:      # détection et fond sur une image réduite...
        img = full.copy()
        img.thumbnail((ANALYSIS_MAX, ANALYSIS_MAX), Image.LANCZOS)
    W, H = img.size
    kx, ky = full.size[0] / W, full.size[1] / H   # ...netteté et pose sur l'oiseau en pleine résolution
    shot.width, shot.height = W, H
    arr = np.asarray(img)

    # Miniature pour le rapport
    th = img.copy()
    th.thumbnail((360, 360))
    buf = io.BytesIO()
    th.save(buf, "JPEG", quality=72)
    shot.thumb = base64.b64encode(buf.getvalue()).decode()

    # --- détection / segmentation de l'oiseau (classe COCO 14)
    res = m.yolo.predict(img, imgsz=1024, conf=0.20, classes=[14], verbose=False, retina_masks=False)[0]
    mask = None
    best = None
    if res.boxes is not None and len(res.boxes):
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(areas * confs))
        best = boxes[i]
        shot.bird_conf = float(confs[i])
        if res.masks is not None:
            mk = res.masks.data[i].cpu().numpy()
            mask = cv2.resize(mk, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5

    # Empreinte rapide de l'image entière (32x32 niveaux de gris centrés) pour reconnaître les rafales
    g = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    g -= g.mean()
    g /= (np.linalg.norm(g) + 1e-6)
    shot.emb_full = [round(float(v), 4) for v in g]

    if best is None:
        # YOLO ne voit rien : CLIP regarde l'image entière (un très gros plan échappe parfois à YOLO)
        shot.p_oiseau = m.prob(m.embed([img]), "oiseau")
        if shot.p_oiseau < 0.5:
            shot.bird = False
            return
        # YOLO ne voit rien mais CLIP voit un oiseau : souvent un très gros plan
        best = np.array([W * 0.1, H * 0.1, W * 0.9, H * 0.9])
        shot.bird_conf = 0.0
    else:
        shot.p_oiseau = 1.0
    shot.bird = True
    x1, y1, x2, y2 = [float(v) for v in best]
    shot.bbox = [x1 / W, y1 / H, x2 / W, y2 / H]
    shot.area = (x2 - x1) * (y2 - y1) / (W * H)
    tol = 0.006
    shot.edges = int(x1 < W * tol) + int(y1 < H * tol) + int(x2 > W * (1 - tol)) + int(y2 > H * (1 - tol))
    if mask is None or mask.sum() < 50:
        mask = np.zeros((H, W), bool)
        mask[int(y1):int(y2), int(x1):int(x2)] = True

    # --- netteté de l'oiseau : sur le recadrage normalisé à 768 px,
    #     percentile haut des tuiles (l'œil / la tête suffit à être net)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = int(max(0, x1)), int(max(0, y1))
    cx2, cy2 = int(min(W, x2)), int(min(H, y2))
    fbox = (int(cx1 * kx), int(cy1 * ky), max(int(cx2 * kx), int(cx1 * kx) + 1), max(int(cy2 * ky), int(cy1 * ky) + 1))
    crop = np.asarray(full.crop(fbox).convert("L"), dtype=np.float32)
    cmask = cv2.resize(mask[cy1:cy2, cx1:cx2].astype(np.uint8), (crop.shape[1], crop.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
    # Jamais d'agrandissement : un petit oiseau agrandi paraîtrait flou, et la mesure
    # ne serait plus comparable d'une série à l'autre. On réduit seulement les grands oiseaux.
    scale = min(1.0, 768.0 / max(crop.shape))
    crop_r = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop
    cmask_r = cv2.resize(cmask, (crop_r.shape[1], crop_r.shape[0]), interpolation=cv2.INTER_NEAREST)
    ek = max(3, min(9, max(crop_r.shape) // 40)) | 1
    cmask_r = cv2.erode(cmask_r, np.ones((ek, ek), np.uint8)) > 0
    lap = cv2.Laplacian(cv2.GaussianBlur(crop_r, (3, 3), 0), cv2.CV_32F)
    tile = max(12, min(48, max(crop_r.shape) // 8))
    vals, norm = [], []
    for ty in range(0, lap.shape[0] - tile + 1, tile // 2):
        for tx in range(0, lap.shape[1] - tile + 1, tile // 2):
            cover = cmask_r[ty:ty + tile, tx:tx + tile].mean()
            lv = float(lap[ty:ty + tile, tx:tx + tile].var())
            if cover > 0.7:
                vals.append(lv)
            if cover > 0.3:
                # même mesure divisée par le contraste local, contour de l'oiseau compris
                # (à l'intérieur d'un oiseau sombre on ne mesurerait que le bruit) :
                # un ciel plus clair ne fait plus passer une photo molle pour plus nette
                norm.append(lv / (float(crop_r[ty:ty + tile, tx:tx + tile].var()) + 25.0))
    if not vals:
        vals = [float(lap[cmask_r].var()) if cmask_r.any() else float(lap.var())]
        norm = [vals[0] / (float(crop_r.var()) + 25.0)]
    shot.sharp_raw = float(np.percentile(vals, 90))
    shot.sharp_norm = float(np.percentile(norm, 90))

    # --- détachement : netteté oiseau vs fond, sur l'image entière réduite à 1024
    s2 = 1024.0 / max(W, H)
    g2 = cv2.resize(gray, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(mask.astype(np.uint8), (g2.shape[1], g2.shape[0]), interpolation=cv2.INTER_NEAREST)
    lap2 = np.abs(cv2.Laplacian(cv2.GaussianBlur(g2, (3, 3), 0), cv2.CV_32F))
    inner = cv2.erode(m2, np.ones((5, 5), np.uint8)) > 0
    outer = cv2.dilate(m2, np.ones((25, 25), np.uint8)) == 0
    if inner.sum() > 20 and outer.sum() > 20:
        shot.bg_ratio = float((np.percentile(lap2[inner], 75) + 1e-3) / (np.percentile(lap2[outer], 75) + 1e-3))
    # écart de couleur Lab entre l'oiseau et un anneau autour
    lab = cv2.cvtColor(cv2.resize(arr, (g2.shape[1], g2.shape[0])), cv2.COLOR_RGB2LAB).astype(np.float32)
    ring = (cv2.dilate(m2, np.ones((41, 41), np.uint8)) > 0) & outer
    if inner.sum() > 20 and ring.sum() > 20:
        shot.color_sep = float(np.linalg.norm(lab[inner].mean(0) - lab[ring].mean(0)))
    # hautes lumières brûlées sur l'oiseau
    rgb_small = cv2.resize(arr, (g2.shape[1], g2.shape[0]))
    if inner.any():
        shot.clipped = float((rgb_small[inner].max(axis=1) >= 250).mean())

    # --- CLIP sur le recadrage de l'oiseau (marge 25 %)
    mx, my = bw * 0.25, bh * 0.25
    side = max(bw + 2 * mx, bh + 2 * my)
    ccx, ccy = (x1 + x2) / 2, (y1 + y2) / 2
    box = (int(max(0, ccx - side / 2) * kx), int(max(0, ccy - side / 2) * ky),
           int(min(W, ccx + side / 2) * kx), int(min(H, ccy + side / 2) * ky))
    crop_img = full.crop(box)
    ce = m.embed([crop_img])
    shot.emb_crop = [round(float(v), 5) for v in ce[0]]
    shot.p_pose = m.prob(ce, "pose")
    shot.p_degage = m.prob(ce, "degage")
    shot.p_qualite = m.prob(ce, "qualite")


# --------------------------------------------------------------------------- notation
def clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def score_all(shots: list[Shot]) -> None:
    birds = [s for s in shots if s.bird and not s.error]
    # Référence de la série pour la netteté corrigée du contraste
    ref = np.percentile([s.sharp_norm for s in birds], 90) if birds else 1.0
    ref = max(ref, 1e-6)
    for s in shots:
        if s.error or not s.bird:
            s.score = 0.0
            s.scores = {}
            continue
        # Netteté : échelle absolue (mesurée sans agrandissement : ~20 = floue, ~250 = nette,
        # calibrée sur de vraies photos) mêlée à la comparaison dans la série (choisir la meilleure d'une rafale).
        sharp_abs = clip01(math.log(max(s.sharp_raw, 1e-3) / 20.0) / math.log(250.0 / 20.0))
        sharp_rel = clip01(s.sharp_norm / ref) ** 3
        sc = {
            "nettete": 0.6 * sharp_abs + 0.4 * sharp_rel,
            # CLIP ViT-L : ~0.9 bonne pose, ~0.7 tête de profil mais oiseau sombre / lointain, ~0.2 tête cachée
            "pose": clip01((s.p_pose - 0.3) / 0.6),
            "taille": clip01(math.sqrt(s.area / 0.18)),
            # peu fiable (CLIP confond « perché sur une branche » et « branche devant ») : poids faible
            "degage": clip01((s.p_degage - 0.2) / 0.6),
            "detache": clip01(0.7 * math.log10(max(s.bg_ratio, 1.0)) / 1.2 + 0.3 * s.color_sep / 40.0),
            "qualite": clip01((s.p_qualite - 0.5) / 0.45),
        }
        total = sum(WEIGHTS[k] * v for k, v in sc.items())
        total -= 0.06 * max(0, s.edges - (1 if s.area > 0.5 else 0))   # oiseau coupé par le cadre
        total -= 0.15 * clip01((s.clipped - 0.05) / 0.25)              # plumage brûlé
        if sc["nettete"] < 0.4:                                         # le flou est éliminatoire
            total *= math.sqrt(sc["nettete"] / 0.4)
        if sc["pose"] < 0.3:                                            # tête cachée / endormi aussi
            total *= 0.5 + 0.5 * sc["pose"] / 0.3
        s.scores = {k: round(v, 3) for k, v in sc.items()}
        s.score = round(100 * clip01(total), 1)


def weaknesses(s: Shot) -> str:
    if s.error:
        return t("err_read", e=s.error)
    if not s.bird:
        return t("no_bird")
    sc = s.scores
    w = []
    if sc["nettete"] < 0.45:
        w.append(t("w_blurry"))
    if sc["pose"] < 0.35:
        w.append(t("w_pose"))
    if sc["taille"] < 0.3:
        w.append(t("w_far"))
    # « obstacle devant » n'est pas affiché : CLIP accuse à tort des oiseaux dégagés (voir README)
    if sc["detache"] < 0.3:
        w.append(t("w_background"))
    if s.edges >= 2 and s.area <= 0.5:
        w.append(t("w_cut"))
    if s.clipped > 0.12:
        w.append(t("w_clipped"))
    return ", ".join(w) or t("w_low")


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    return float(np.dot(np.asarray(a), np.asarray(b)))


def similar(a: Shot, b: Shot, args) -> bool:
    """Deux prises 'se ressemblent' (même rafale ou même scène)."""
    dt = abs(a.taken - b.taken)
    sim = 0.5 * cosine(a.emb_full, b.emb_full) + 0.5 * cosine(a.emb_crop or a.emb_full, b.emb_crop or b.emb_full)
    if dt <= args.burst_gap and sim >= args.burst_sim:
        return True
    return dt <= args.scene_gap and sim >= args.scene_sim


def select(shots: list[Shot], args) -> None:
    # Groupes (composantes connexes) dans l'ordre chronologique, pour le rapport
    order = sorted(shots, key=lambda s: s.taken)
    gid = 0
    for i, s in enumerate(order):
        if i and s.bird and order[i - 1].bird and similar(s, order[i - 1], args):
            s.group = order[i - 1].group
        else:
            gid += 1
            s.group = gid

    kept: list[Shot] = []
    for s in sorted(shots, key=lambda s: -s.score):
        s.kept = False
        if s.error or not s.bird:
            s.reason = weaknesses(s)
            continue
        if s.score < args.min_score:
            s.reason = t("r_score", s=f"{s.score:.0f}", m=f"{args.min_score:.0f}", w=weaknesses(s))
            continue
        dup = next((k for k in kept if similar(s, k, args)), None)
        if dup:
            s.reason = t("r_dup", f=Path(dup.source).name, s=f"{dup.score:.0f}")
            continue
        if args.max and len(kept) >= args.max:
            s.reason = t("r_max", n=args.max)
            continue
        s.kept = True
        s.reason = t("r_kept")
        kept.append(s)


# --------------------------------------------------------------------------- sorties
def copy_kept(folder: Path, shots: list[Shot], dry: bool) -> int:
    out = folder / OUT_DIR
    out.mkdir(exist_ok=True)
    man = out / MANIFEST_NAME
    # retire les copies d'une exécution précédente (seulement celles faites par BestBirdPics)
    if man.exists():
        try:
            for f in json.loads(man.read_text(encoding="utf-8")):
                p = out / f
                if p.exists() and not dry:
                    p.unlink()
        except Exception:
            pass
    copied = []
    for s in shots:
        if not s.kept:
            continue
        for f in s.files:
            if not dry:
                shutil.copy2(folder / f, out / f)
            copied.append(f)
    if not dry:
        man.write_text(json.dumps(copied, ensure_ascii=False), encoding="utf-8")
    return len(copied)


def write_csv(folder: Path, shots: list[Shot]) -> None:
    out = folder / OUT_DIR / f"{t('report_file')}.csv"
    # Excel français : « ; » et virgule décimale ; Excel anglais : « , » et point
    sep, dec = (";", ",") if LANG == "fr" else (",", ".")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=sep)
        w.writerow(t("csv_head"))
        for s in sorted(shots, key=lambda s: s.taken):
            sc = s.scores or {}
            w.writerow([s.source, t("yes") if s.kept else t("no"), str(s.score).replace(".", dec), s.group] +
                       [str(sc.get(k, "")).replace(".", dec) for k in WEIGHTS] + [s.reason])


def write_html(folder: Path, shots: list[Shot], args, elapsed: float) -> Path:
    out = folder / OUT_DIR / f"{t('report_file')}.html"
    kept = [s for s in shots if s.kept]
    labels = t("labels")

    def card(s: Shot) -> str:
        bars = "".join(
            f'<div class="bar"><span>{labels[k]}</span><i style="--v:{int(100 * s.scores.get(k, 0))}%"></i></div>'
            for k in WEIGHTS if k != "degage") if s.scores else ""   # « dégagé » : trop peu fiable pour l'afficher
        box = ""
        if s.bbox:
            x1, y1, x2, y2 = s.bbox
            box = (f'<b class="box" style="left:{x1 * 100:.1f}%;top:{y1 * 100:.1f}%;'
                   f'width:{(x2 - x1) * 100:.1f}%;height:{(y2 - y1) * 100:.1f}%"></b>')
        when = datetime.fromtimestamp(s.taken).strftime("%H:%M:%S") if s.taken else ""
        return (f'<figure class="{"kept" if s.kept else "rej"}" data-kept="{int(s.kept)}">'
                f'<div class="img"><img loading="lazy" src="data:image/jpeg;base64,{s.thumb}">{box}'
                f'<em>{s.score:.0f}</em></div>'
                f'<figcaption><strong>{html.escape(s.source)}</strong> <small>{when}</small>'
                f'<p>{html.escape(s.reason)}</p>{bars}</figcaption></figure>')

    groups: dict[int, list[Shot]] = {}
    for s in sorted(shots, key=lambda s: s.taken):
        groups.setdefault(s.group, []).append(s)
    # Les photos isolées consécutives partagent une grille ; chaque rafale a son cadre
    sections, loose = [], []

    def flush():
        if loose:
            sections.append(f'<section class="group"><div class="grid">{"".join(loose)}</div></section>')
            loose.clear()

    for g, items in groups.items():
        if len(items) == 1:
            loose.append(card(items[0]))
            continue
        flush()
        sections.append(f'<section class="group multi"><h3>{t("burst_title", n=len(items))}</h3>'
                        f'<div class="grid">{"".join(card(s) for s in items)}</div></section>')
    flush()

    css = """
:root{--bg:#f6f5f2;--fg:#1d1d1b;--muted:#6b6a66;--card:#fff;--line:#e2e0da;--ok:#2f7d4f;--ok-bg:#e5f2ea;--bar:#3d7fb5;--rej:.55}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--muted:#9c9a94;--card:#222220;--line:#33322f;--ok:#5cc489;--ok-bg:#1d3326;--bar:#6aa8dd}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:14px 20px;display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}
h1{font-size:20px;margin:0}header .stat{color:var(--muted)}label{cursor:pointer;user-select:none}
main{padding:16px 20px 60px}h3{font-size:13px;font-weight:600;color:var(--muted);margin:0 0 8px}
.group{margin-bottom:18px}.group.multi{border:1px dashed var(--line);border-radius:10px;padding:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
figure.kept{border:2px solid var(--ok);box-shadow:0 0 0 3px var(--ok-bg)}figure.rej .img img{opacity:var(--rej)}
.img{position:relative;line-height:0}.img img{width:100%;height:auto}
.box{position:absolute;border:1.5px solid #ffd54a;border-radius:2px;pointer-events:none}
.img em{position:absolute;right:6px;top:6px;font-style:normal;font-weight:700;line-height:1;background:rgba(0,0,0,.65);color:#fff;padding:4px 7px;border-radius:12px}
figure.kept .img em{background:var(--ok)}
figcaption{padding:8px 10px 10px}figcaption strong{overflow-wrap:anywhere}figcaption small{color:var(--muted)}figcaption p{margin:4px 0 6px;color:var(--muted);font-size:12px}
.bar{display:grid;grid-template-columns:82px 1fr;align-items:center;gap:6px;font-size:11px;color:var(--muted)}
.bar i{height:5px;border-radius:3px;background:linear-gradient(90deg,var(--bar) var(--v),var(--line) var(--v))}
body.only-kept figure.rej{display:none}body.only-kept .group:not(:has(figure.kept)){display:none}
@media (max-width:520px){header,main{padding-left:16px;padding-right:16px}}
"""
    stat = t("report_stat", kp=tp("p_kept", len(kept)), n=len(shots), sc=tp("p_scenes", len(groups)),
             m=f"{args.min_score:.0f}", t=f"{elapsed / 60:.1f}")
    page = f"""<!doctype html><html lang="{LANG}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>BestBirdPics – {html.escape(folder.name)}</title>
<style>{css}</style></head><body><header><h1>BestBirdPics — {html.escape(folder.name)}</h1>
<span class="stat">{stat}</span>
<label><input type="checkbox" onchange="document.body.classList.toggle('only-kept',this.checked)"> {t("only_kept")}</label>
</header><main>{"".join(sections)}</main></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out


# --------------------------------------------------------------------------- choix du dossier
def scan_photo_folders(root: Path) -> list[tuple[Path, int]]:
    """Sous-dossiers (tous niveaux) contenant des photos, sans les dossiers BestBirdPics ni cachés."""
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in OUT_DIRS_ALL and not d.startswith("."))
        p = Path(dirpath)
        if p == root:
            continue
        try:
            n = len(find_shots(p))
        except OSError:
            continue
        if n:
            found.append((p, n))
    return found


def _set_icon(win) -> None:
    ico = Path(__file__).with_name("bestbirdpics.ico")
    try:
        if ico.exists():
            win.iconbitmap(default=str(ico))
    except Exception:
        pass


def _ask_subfolders(root, folder: Path, n: int, subs: list[tuple[Path, int]]) -> str:
    """Fenêtre : traiter les sous-dossiers ? Retourne 'all', 'this', 'other' ou ''."""
    import tkinter as tk
    total = sum(c for _, c in subs)
    lines = [f"   •  {p.relative_to(folder)}  ({_n(c)})" for p, c in subs[:10]]
    if len(subs) > 10:
        lines.append("   •  " + t("more", n=len(subs) - 10))
    k = "1" if len(subs) == 1 else "n"
    if n:
        head = (t("dlg_has", name=folder.name, np=_n(n)) + "\n\n"
                + t(f"dlg_also_{k}", n=len(subs), np=_n(total)))
        buttons = [(t("btn_all"), "all"), (t("btn_this"), "this"), (t("btn_cancel"), "")]
    else:
        head = t(f"dlg_none_{k}", name=folder.name, n=len(subs), np=_n(total))
        buttons = [(t("btn_subs"), "all"), (t("btn_other"), "other"), (t("btn_cancel"), "")]
    text = head + "\n" + "\n".join(lines) + "\n\n" + t("dlg_own")

    result = {"v": ""}
    win = tk.Toplevel(root)
    win.title("BestBirdPics")
    _set_icon(win)
    win.attributes("-topmost", True)
    win.resizable(False, False)
    tk.Label(win, text=text, justify="left", anchor="w", padx=18, pady=14,
             font=("Segoe UI", 10)).pack(fill="x")
    bar = tk.Frame(win, padx=14, pady=12)
    bar.pack(fill="x")
    for label, value in buttons:
        def choose(v=value):
            result["v"] = v
            win.destroy()
        tk.Button(bar, text=label, command=choose, padx=10, pady=4,
                  font=("Segoe UI", 10)).pack(side="left", padx=4)
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    win.update_idletasks()
    x = (win.winfo_screenwidth() - win.winfo_width()) // 2
    y = (win.winfo_screenheight() - win.winfo_height()) // 3
    win.geometry(f"+{x}+{y}")
    win.focus_force()
    win.grab_set()
    root.wait_window(win)
    return result["v"]


def _dpi_aware() -> None:
    """Fenêtres nettes sur les écrans à mise à l'échelle (125 %, 150 %...)."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def choose_folders_gui() -> tuple[Path | None, list[Path]]:
    """Demande le dossier, vérifie qu'il contient des photos, demande pour les sous-dossiers."""
    import tkinter as tk
    from tkinter import filedialog, messagebox
    _dpi_aware()
    root = tk.Tk()
    root.withdraw()
    _set_icon(root)
    root.attributes("-topmost", True)
    try:
        initial = None
        while True:
            d = filedialog.askdirectory(parent=root, title=t("pick_title"), initialdir=initial, mustexist=True)
            if not d:
                return None, []
            folder = Path(d).resolve()
            initial = str(folder)
            log(t("searching", f=folder))
            n = len(find_shots(folder))
            subs = scan_photo_folders(folder)
            if not n and not subs:
                messagebox.showwarning("BestBirdPics", t("no_photo_dlg", name=folder.name), parent=root)
                continue
            if not subs:
                return folder, [folder]
            choice = _ask_subfolders(root, folder, n, subs)
            if choice == "all":
                return folder, ([folder] if n else []) + [p for p, _ in subs]
            if choice == "this":
                return folder, [folder]
            if choice == "other":
                continue
            return None, []
    finally:
        root.destroy()


# --------------------------------------------------------------------------- programme
class LazyModels:
    """Les modèles ne sont chargés qu'une fois, et seulement s'il y a des photos à analyser."""
    def __init__(self, args):
        self.args = args
        self.models = None

    def get(self) -> Models:
        if self.models is None:
            cname, cpre = self.args.clip.split(":", 1)
            self.models = Models(cname, cpre, self.args.yolo)
        return self.models


def process_folder(folder: Path, args, lazy: LazyModels) -> dict:
    shots = find_shots(folder)
    log("")
    log(t("folder_head", f=folder, np=_n(len(shots))))

    (folder / OUT_DIR).mkdir(exist_ok=True)
    cache_path = folder / OUT_DIR / CACHE_NAME
    cache = {}
    if cache_path.exists() and not args.reanalyse:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("version") == CACHE_VERSION and data.get("clip") == args.clip:
                cache = data["shots"]
        except Exception:
            cache = {}

    t0 = time.time()
    todo = []
    for s in shots:
        c = cache.get(s.source)
        src = folder / s.source
        if c and c.get("_mtime") == src.stat().st_mtime and c.get("_size") == src.stat().st_size:
            for k, v in c.items():
                if not k.startswith("_") and hasattr(s, k) and k not in ("files", "scores", "kept", "reason", "group"):
                    setattr(s, k, v)
        else:
            todo.append(s)

    if todo:
        models = lazy.get()
        t0 = time.time()
        for i, s in enumerate(todo, 1):
            t1 = time.time()
            try:
                s.taken = capture_time(folder, s)
                analyse(folder, s, models)
            except Exception as e:  # une photo illisible ne bloque pas le reste
                s.error = f"{type(e).__name__}: {e}"
            eta = (time.time() - t0) / i * (len(todo) - i)
            state = t("st_err", e=s.error) if s.error else (t("st_bird") if s.bird else t("st_nobird"))
            log(t("progress", i=i, n=len(todo), f=s.source, st=state, s=time.time() - t1, m=eta / 60))
            if i % 20 == 0 or i == len(todo):
                save_cache(cache_path, folder, shots, args)
    else:
        log(t("cached"))

    score_all(shots)
    select(shots, args)
    n = copy_kept(folder, shots, args.dry_run)
    kept = sorted([s for s in shots if s.kept], key=lambda s: -s.score)
    log(t("kept_summary", kp=tp("p_kept", len(kept)), n=len(shots), fc=tp("p_files", n), d=folder / OUT_DIR))
    for s in kept:
        log(f"  {s.score:5.1f}  {s.source}")
    rep = None
    if not args.dry_run:
        write_csv(folder, shots)
        rep = write_html(folder, shots, args, time.time() - t0)
        log(t("report_at", p=rep))
    return {"folder": folder, "kept": len(kept), "total": len(shots), "report": rep}


def write_summary(top: Path, results: list[dict]) -> Path:
    """Sommaire quand plusieurs dossiers ont été traités : un lien vers chaque rapport."""
    out_dir = top / OUT_DIR
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{t('summary_file')}.html"
    cols = t("sum_cols")
    rows = []
    for r in results:
        name = "." if r["folder"] == top else str(r["folder"].relative_to(top))
        link = os.path.relpath(r["report"], out_dir).replace("\\", "/") if r["report"] else ""
        rows.append(f'<tr><td><a href="{html.escape(link)}">{html.escape(name)}</a></td>'
                    f'<td>{r["kept"]}</td><td>{r["total"]}</td></tr>')
    kept = sum(r["kept"] for r in results)
    total = sum(r["total"] for r in results)
    page = f"""<!doctype html><html lang="{LANG}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>BestBirdPics – {t("sum_title")}</title><style>
:root{{--bg:#f6f5f2;--fg:#1d1d1b;--muted:#6b6a66;--card:#fff;--line:#e2e0da;--link:#2f6f3e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe7;--muted:#9c9a94;--card:#222220;--line:#33322f;--link:#7fcf95}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif;padding:24px 16px}}
main{{max-width:760px;margin:0 auto}}h1{{font-size:22px;margin:0 0 4px}}p{{color:var(--muted);margin:0 0 18px}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}}
th,td{{text-align:left;padding:10px 14px;border-bottom:1px solid var(--line)}}th{{color:var(--muted);font-weight:600;font-size:13px}}
td:not(:first-child),th:not(:first-child){{text-align:right;width:90px}}a{{color:var(--link);font-weight:600}}
</style></head><body><main><h1>BestBirdPics — {html.escape(top.name)}</h1>
<p>{t("sum_text", kp=tp("p_kept", kept), n=total, f=len(results))}</p>
<table><tr><th>{cols[0]}</th><th>{cols[1]}</th><th>{cols[2]}</th></tr>{"".join(rows)}</table></main></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out


def main() -> int:
    global LANG
    # --lang est lu avant tout, pour que l'aide (-h) soit déjà dans la bonne langue
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--lang", choices=["fr", "en"])
    early, _ = pre.parse_known_args()
    if early.lang:
        LANG = early.lang

    ap = argparse.ArgumentParser(description=t("h_desc"))
    ap.add_argument("dossier", nargs="?", metavar="folder" if LANG == "en" else "dossier", help=t("h_folder"))
    ap.add_argument("--subfolders", "--sous-dossiers", dest="sous_dossiers", action="store_true", help=t("h_sub"))
    ap.add_argument("--min-score", type=float, default=55, help=t("h_min"))
    ap.add_argument("--max", type=int, default=0, help=t("h_max"))
    ap.add_argument("--burst-gap", type=float, default=4, help=t("h_bgap"))
    ap.add_argument("--burst-sim", type=float, default=0.85, help=t("h_bsim"))
    ap.add_argument("--scene-gap", type=float, default=300, help=t("h_sgap"))
    ap.add_argument("--scene-sim", type=float, default=0.93, help=t("h_ssim"))
    ap.add_argument("--clip", default="ViT-L-14:datacomp_xl_s13b_b90k", help=t("h_clip"))
    ap.add_argument("--yolo", default="yolo11m-seg.pt", help=t("h_yolo"))
    ap.add_argument("--reanalyse", "--reanalyze", action="store_true", help=t("h_re"))
    ap.add_argument("--dry-run", action="store_true", help=t("h_dry"))
    ap.add_argument("--no-open", action="store_true", help=t("h_noopen"))
    ap.add_argument("--download-models", action="store_true", help=t("h_dl"))
    ap.add_argument("--lang", choices=["fr", "en"], help=t("h_lang"))
    args = ap.parse_args()

    if args.download_models:
        LazyModels(args).get()
        log(t("models_ready"))
        return 0

    if args.dossier:
        top = Path(args.dossier).expanduser().resolve()
        if not top.is_dir():
            log(t("not_found", f=top))
            return 1
        folders = [top] if find_shots(top) else []
        subs = scan_photo_folders(top)
        if args.sous_dossiers:
            folders += [p for p, _ in subs]
        elif subs:
            log(t("subs_ignored", n=len(subs)))
        if not folders:
            log(t("no_photos"))
            return 1
    else:
        top, folders = choose_folders_gui()
        if not folders:
            log(t("no_folder"))
            return 1

    lazy = LazyModels(args)
    results = [process_folder(f, args, lazy) for f in folders]

    if args.dry_run:
        return 0
    if len(results) > 1:
        rep = write_summary(top, results)
        log("")
        log(t("done_multi", kp=tp("p_kept", sum(r["kept"] for r in results)),
              n=sum(r["total"] for r in results), f=len(results)))
        log(t("summary_at", p=rep))
    else:
        rep = results[0]["report"]
    if not args.no_open and rep:
        try:
            os.startfile(rep)  # type: ignore[attr-defined]
        except Exception:
            pass
    return 0


def save_cache(cache_path: Path, folder: Path, shots: list[Shot], args) -> None:
    data = {}
    for s in shots:
        if not s.source or (not s.thumb and not s.error):
            continue
        d = asdict(s)
        for k in ("scores", "kept", "reason", "group", "files"):
            d.pop(k, None)
        st = (folder / s.source).stat()
        d["_mtime"], d["_size"] = st.st_mtime, st.st_size
        data[s.source] = d
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": CACHE_VERSION, "clip": args.clip, "shots": data}), encoding="utf-8")
    tmp.replace(cache_path)


if __name__ == "__main__":
    sys.exit(main())
