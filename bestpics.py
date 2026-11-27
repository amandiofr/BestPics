"""BestPics - sélectionne les meilleures photos d'oiseaux d'un répertoire.

Usage :
    python bestpics.py <dossier> [options]
    python bestpics.py            (ouvre une fenêtre pour choisir le dossier)

Pour chaque photo (RAW ou JPEG) :
  - détection et détourage de l'oiseau (YOLO segmentation)
  - netteté mesurée sur l'oiseau, comparée au fond (détachement)
  - taille de l'oiseau dans l'image (proximité)
  - pose / œil visible, absence de branches devant, qualité générale (CLIP)
Puis regroupement des rafales / photos qui se ressemblent : on garde la meilleure.
Les fichiers retenus (RAW + JPEG jumeau + .xmp) sont copiés dans <dossier>/BestPics,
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
OUT_DIR = "BestPics"
CACHE_NAME = ".bestpics_cache.json"
MANIFEST_NAME = ".bestpics_manifest.json"
ANALYSIS_MAX = 2400          # côté long max de l'image analysée
CACHE_VERSION = 3

# Poids du score final (somme = 1)
WEIGHTS = {"nettete": 0.30, "pose": 0.25, "taille": 0.15, "degage": 0.12, "detache": 0.10, "qualite": 0.08}

# Invites CLIP : (positives, négatives)
PROMPTS = {
    "pose": (
        ["a close-up photo of a bird in profile with its eye clearly visible",
         "a bird looking towards the camera, its eye visible",
         "a bird with its head turned sideways showing its eye"],
        ["a bird seen from behind with its head turned away",
         "a bird with its head hidden or tucked under its wing",
         "a bird preening its feathers, head buried",
         "a bird flying away from the camera, seen from behind"],
    ),
    "degage": (
        ["a bird in clear view, nothing in front of it",
         "a bird perched in the open with a clean background"],
        ["a bird partially hidden behind branches and leaves",
         "a bird obstructed by twigs, grass or reeds in the foreground"],
    ),
    "qualite": (
        ["a sharp, well exposed professional wildlife photograph of a bird",
         "an award winning bird photo"],
        ["a blurry, out of focus photo of a bird",
         "a dark, underexposed or overexposed photo of a bird",
         "a bad snapshot of a distant bird"],
    ),
    "oiseau": (
        ["a photo of a bird"],
        ["a photo of trees, branches and sky with no animal",
         "a photo of water or grass with no animal",
         "a blurry photo with nothing in it"],
    ),
}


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
    sharp_raw: float = 0.0         # netteté brute de l'oiseau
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
    if max(img.size) > ANALYSIS_MAX:
        img.thumbnail((ANALYSIS_MAX, ANALYSIS_MAX), Image.LANCZOS)
    return img


def _apply_flip(img, flip: int):
    from PIL import Image
    if flip == 3:
        return img.transpose(Image.ROTATE_180)
    if flip == 5:
        return img.transpose(Image.ROTATE_90)
    if flip == 6:
        return img.transpose(Image.ROTATE_270)
    return img


def capture_time(folder: Path, shot: Shot) -> float:
    """Date de prise de vue EXIF (avec sous-secondes), sinon date du fichier."""
    import exifread
    for name in shot.files:
        p = folder / name
        if p.suffix.lower() in SIDECAR_EXTS:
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
        log(f"Chargement de YOLO ({yolo_model})...")
        self.yolo = YOLO(str(model_dir / yolo_model) if (model_dir / yolo_model).exists() else yolo_model)
        if not (model_dir / yolo_model).exists() and Path(yolo_model).exists():
            shutil.move(yolo_model, model_dir / yolo_model)
        log(f"Chargement de CLIP ({clip_model} / {clip_pretrained})...")
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained, cache_dir=str(model_dir / "clip"))
        self.clip.eval()
        tok = open_clip.get_tokenizer(clip_model)
        self.text = {}
        with torch.no_grad():
            for k, (pos, neg) in PROMPTS.items():
                t = self.clip.encode_text(tok(pos + neg))
                t = t / t.norm(dim=-1, keepdim=True)
                self.text[k] = (t, len(pos))

    def embed(self, pil_imgs):
        with self.torch.no_grad():
            x = self.torch.stack([self.preprocess(im) for im in pil_imgs])
            e = self.clip.encode_image(x)
            return e / e.norm(dim=-1, keepdim=True)

    def prob(self, emb, key: str) -> float:
        t, npos = self.text[key]
        logits = 100.0 * emb @ t.T
        p = logits.softmax(dim=-1)[0]
        return float(p[:npos].sum())


# --------------------------------------------------------------------------- analyse
def analyse(folder: Path, shot: Shot, m: Models) -> None:
    import cv2
    from PIL import Image
    img = load_image(folder / shot.source)
    W, H = img.size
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

    full_emb = m.embed([img])
    shot.emb_full = [round(float(v), 5) for v in full_emb[0]]
    shot.p_oiseau = m.prob(full_emb, "oiseau")

    if best is None:
        if shot.p_oiseau < 0.5:
            shot.bird = False
            return
        # YOLO ne voit rien mais CLIP voit un oiseau : souvent un très gros plan
        best = np.array([W * 0.1, H * 0.1, W * 0.9, H * 0.9])
        shot.bird_conf = 0.0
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
    crop = gray[cy1:cy2, cx1:cx2]
    cmask = mask[cy1:cy2, cx1:cx2].astype(np.uint8)
    scale = 768.0 / max(crop.shape)
    crop_r = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    cmask_r = cv2.resize(cmask, (crop_r.shape[1], crop_r.shape[0]), interpolation=cv2.INTER_NEAREST)
    cmask_r = cv2.erode(cmask_r, np.ones((9, 9), np.uint8)) > 0
    lap = cv2.Laplacian(cv2.GaussianBlur(crop_r, (3, 3), 0), cv2.CV_32F)
    tile = 48
    vals = []
    for ty in range(0, lap.shape[0] - tile + 1, tile // 2):
        for tx in range(0, lap.shape[1] - tile + 1, tile // 2):
            if cmask_r[ty:ty + tile, tx:tx + tile].mean() > 0.7:
                vals.append(float(lap[ty:ty + tile, tx:tx + tile].var()))
    if not vals:
        vals = [float(lap[cmask_r].var()) if cmask_r.any() else float(lap.var())]
    shot.sharp_raw = float(np.percentile(vals, 90))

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
    box = (int(max(0, ccx - side / 2)), int(max(0, ccy - side / 2)),
           int(min(W, ccx + side / 2)), int(min(H, ccy + side / 2)))
    crop_img = img.crop(box)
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
    # La netteté brute dépend de l'appareil / ISO : on la normalise sur la série
    ref = np.percentile([s.sharp_raw for s in birds], 90) if birds else 1.0
    ref = max(ref, 1e-6)
    for s in shots:
        if s.error or not s.bird:
            s.score = 0.0
            s.scores = {}
            continue
        sc = {
            "nettete": clip01(math.log1p(s.sharp_raw) / math.log1p(ref)) ** 3,
            "pose": clip01((s.p_pose - 0.15) / 0.7),
            "taille": clip01(math.sqrt(s.area / 0.18)),
            "degage": clip01((s.p_degage - 0.1) / 0.8),
            "detache": clip01(0.7 * math.log10(max(s.bg_ratio, 1.0)) / 1.2 + 0.3 * s.color_sep / 40.0),
            "qualite": clip01((s.p_qualite - 0.1) / 0.8),
        }
        total = sum(WEIGHTS[k] * v for k, v in sc.items())
        total -= 0.06 * max(0, s.edges - (1 if s.area > 0.5 else 0))   # oiseau coupé par le cadre
        total -= 0.15 * clip01((s.clipped - 0.05) / 0.25)              # plumage brûlé
        if sc["nettete"] < 0.4:                                         # le flou est éliminatoire
            total *= math.sqrt(sc["nettete"] / 0.4)
        s.scores = {k: round(v, 3) for k, v in sc.items()}
        s.score = round(100 * clip01(total), 1)


def weaknesses(s: Shot) -> str:
    if s.error:
        return "erreur de lecture : " + s.error
    if not s.bird:
        return "pas d'oiseau détecté"
    sc = s.scores
    w = []
    if sc["nettete"] < 0.45:
        w.append("floue")
    if sc["pose"] < 0.35:
        w.append("tête tournée / œil peu visible")
    if sc["taille"] < 0.3:
        w.append("oiseau trop loin")
    if sc["degage"] < 0.35:
        w.append("obstacle devant (branches)")
    if sc["detache"] < 0.3:
        w.append("se détache mal du fond")
    if s.edges >= 2 and s.area <= 0.5:
        w.append("oiseau coupé par le cadre")
    if s.clipped > 0.12:
        w.append("plumage surexposé")
    return ", ".join(w) or "score trop bas"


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
            s.reason = f"score {s.score:.0f} < {args.min_score:.0f} : " + weaknesses(s)
            continue
        dup = next((k for k in kept if similar(s, k, args)), None)
        if dup:
            s.reason = f"ressemble à {Path(dup.source).name} (meilleure : {dup.score:.0f})"
            continue
        if args.max and len(kept) >= args.max:
            s.reason = f"limite de {args.max} photos atteinte"
            continue
        s.kept = True
        s.reason = "retenue"
        kept.append(s)


# --------------------------------------------------------------------------- sorties
def copy_kept(folder: Path, shots: list[Shot], dry: bool) -> int:
    out = folder / OUT_DIR
    out.mkdir(exist_ok=True)
    man = out / MANIFEST_NAME
    # retire les copies d'une exécution précédente (seulement celles faites par BestPics)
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
    out = folder / OUT_DIR / "rapport.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["fichier", "retenue", "score", "groupe", "nettete", "pose", "taille", "degage",
                    "detache", "qualite", "raison"])
        for s in sorted(shots, key=lambda s: s.taken):
            sc = s.scores or {}
            w.writerow([s.source, "oui" if s.kept else "non", s.score, s.group] +
                       [str(sc.get(k, "")).replace(".", ",") for k in WEIGHTS] + [s.reason])


def write_html(folder: Path, shots: list[Shot], args, elapsed: float) -> Path:
    out = folder / OUT_DIR / "rapport.html"
    kept = [s for s in shots if s.kept]
    labels = {"nettete": "Netteté", "pose": "Pose / œil", "taille": "Proximité", "degage": "Dégagé",
              "detache": "Détachement", "qualite": "Qualité"}

    def card(s: Shot) -> str:
        bars = "".join(
            f'<div class="bar"><span>{labels[k]}</span><i style="--v:{int(100 * s.scores.get(k, 0))}%"></i></div>'
            for k in WEIGHTS) if s.scores else ""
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
    sections = []
    for g, items in groups.items():
        cls = "group multi" if len(items) > 1 else "group"
        title = f"Rafale / scène — {len(items)} photos" if len(items) > 1 else ""
        sections.append(f'<section class="{cls}">{f"<h3>{title}</h3>" if title else ""}'
                        f'<div class="grid">{"".join(card(s) for s in items)}</div></section>')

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
figcaption{padding:8px 10px 10px}figcaption small{color:var(--muted)}figcaption p{margin:4px 0 6px;color:var(--muted);font-size:12px}
.bar{display:grid;grid-template-columns:82px 1fr;align-items:center;gap:6px;font-size:11px;color:var(--muted)}
.bar i{height:5px;border-radius:3px;background:linear-gradient(90deg,var(--bar) var(--v),var(--line) var(--v))}
body.only-kept figure.rej{display:none}body.only-kept .group:not(:has(figure.kept)){display:none}
@media (max-width:520px){header,main{padding-left:16px;padding-right:16px}}
"""
    page = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>BestPics – {html.escape(folder.name)}</title>
<style>{css}</style></head><body><header><h1>BestPics — {html.escape(folder.name)}</h1>
<span class="stat">{len(kept)} retenues sur {len(shots)} photos · {len(groups)} scènes · seuil {args.min_score:.0f} · analyse {elapsed / 60:.1f} min</span>
<label><input type="checkbox" onchange="document.body.classList.toggle('only-kept',this.checked)"> Seulement les retenues</label>
</header><main>{"".join(sections)}</main></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out


# --------------------------------------------------------------------------- programme
def pick_folder() -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        d = filedialog.askdirectory(title="BestPics – choisir le dossier de photos")
        root.destroy()
        return d
    except Exception:
        return input("Dossier de photos : ").strip().strip('"')


def main() -> int:
    ap = argparse.ArgumentParser(description="Sélectionne les meilleures photos d'oiseaux d'un dossier.")
    ap.add_argument("dossier", nargs="?", help="dossier contenant les photos")
    ap.add_argument("--min-score", type=float, default=50, help="score minimal pour être retenue (0-100, défaut 50)")
    ap.add_argument("--max", type=int, default=0, help="nombre maximum de photos retenues (0 = pas de limite)")
    ap.add_argument("--burst-gap", type=float, default=4, help="écart max (s) entre deux photos d'une rafale")
    ap.add_argument("--burst-sim", type=float, default=0.85, help="ressemblance min pour une rafale (0-1)")
    ap.add_argument("--scene-gap", type=float, default=300, help="écart max (s) pour une même scène")
    ap.add_argument("--scene-sim", type=float, default=0.93, help="ressemblance min pour une même scène (0-1)")
    ap.add_argument("--clip", default="ViT-B-16:laion2b_s34b_b88k", help="modèle CLIP open_clip nom:pretrained")
    ap.add_argument("--yolo", default="yolo11m-seg.pt", help="modèle YOLO de segmentation")
    ap.add_argument("--reanalyse", action="store_true", help="ignore le cache et réanalyse tout")
    ap.add_argument("--dry-run", action="store_true", help="n'écrit/copie rien, affiche seulement")
    ap.add_argument("--no-open", action="store_true", help="n'ouvre pas le rapport à la fin")
    ap.add_argument("--download-models", action="store_true", help="télécharge les modèles d'IA puis quitte")
    args = ap.parse_args()

    if args.download_models:
        cname, cpre = args.clip.split(":", 1)
        Models(cname, cpre, args.yolo)
        log("Modèles prêts.")
        return 0

    folder = args.dossier or pick_folder()
    if not folder:
        return 1
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        log(f"Dossier introuvable : {folder}")
        return 1
    shots = find_shots(folder)
    if not shots:
        log("Aucune photo trouvée.")
        return 1
    log(f"{len(shots)} photos dans {folder}")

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
        cname, cpre = args.clip.split(":", 1)
        models = Models(cname, cpre, args.yolo)
        for i, s in enumerate(todo, 1):
            t1 = time.time()
            try:
                s.taken = capture_time(folder, s)
                analyse(folder, s, models)
            except Exception as e:  # une photo illisible ne bloque pas le reste
                s.error = f"{type(e).__name__}: {e}"
            eta = (time.time() - t0) / i * (len(todo) - i)
            state = "ERREUR " + s.error if s.error else ("oiseau" if s.bird else "pas d'oiseau")
            log(f"[{i}/{len(todo)}] {s.source} – {state} ({time.time() - t1:.1f}s, reste ~{eta / 60:.0f} min)")
            if i % 20 == 0 or i == len(todo):
                save_cache(cache_path, folder, shots, args)
    else:
        log("Analyse déjà en cache, notation seule.")

    score_all(shots)
    select(shots, args)
    n = copy_kept(folder, shots, args.dry_run)
    kept = sorted([s for s in shots if s.kept], key=lambda s: -s.score)
    log("")
    log(f"{len(kept)} photos retenues sur {len(shots)} ({n} fichiers copiés dans {folder / OUT_DIR}) :")
    for s in kept:
        log(f"  {s.score:5.1f}  {s.source}")
    if not args.dry_run:
        write_csv(folder, shots)
        rep = write_html(folder, shots, args, time.time() - t0)
        log(f"Rapport : {rep}")
        if not args.no_open:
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
