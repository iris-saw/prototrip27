"""Ajoute un panneau d'informations à droite de la vidéo squelette.

Usage (depuis le dossier du projet) :
    python render_overlay.py outputs/votre_video_skeleton.mp4 \
        outputs/votre_video_angles.csv outputs/votre_video_repetitions.csv

Écrit outputs/votre_video_overlay.mp4 (ou --out chemin.mp4).
Le texte est en ASCII : OpenCV ne dessine pas les accents.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PANEL_W = 340
BG = (35, 35, 35)
WHITE = (240, 240, 240)
GREY = (160, 160, 160)
GREEN = (80, 190, 80)
ORANGE = (40, 150, 240)   # BGR
RED = (60, 60, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _fmt(v, unit="°"):
    return "--" if v is None or not np.isfinite(v) else f"{v:.0f} deg"


def _text(img, s, x, y, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def build_panel(h, t, row, reps, n_total):
    """Dessine le panneau pour l'instant t (secondes) ; row = ligne d'angles de l'image (ou None)."""
    p = np.full((h, PANEL_W, 3), BG, np.uint8)
    knee = hip = back = vis = np.nan
    if row is not None:
        knee, hip, back = row["knee_angle_deg"], row["hip_angle_deg"], row["back_inclination_deg"]
        vis = row.get("selected_side_min_visibility", np.nan)

    active = reps[(reps["start_time_s"] <= t) & (t <= reps["end_time_s"])] if len(reps) else reps
    done = reps[reps["bottom_time_s"] <= t] if len(reps) else reps
    rep_label = f"Repetition {int(active.iloc[0]['rep'])} / {n_total}" if len(active) else (
        f"Repetition {int(done.iloc[-1]['rep'])} / {n_total}" if len(done) else f"Repetition 0 / {n_total}")

    k = min(1.0, h / 640)   # compacte la mise en page si la video est petite
    y = int(40 * k)
    _text(p, rep_label, 20, y, 0.7, WHITE, 2); y += int(55 * k)
    for name, val in (("Genou", knee), ("Hanche", hip), ("Dos (vs vertical)", back)):
        _text(p, name, 20, y, 0.5, GREY); y += int(32 * k)
        _text(p, _fmt(val), 20, y, 1.0, WHITE, 2); y += int(52 * k)
    _text(p, "Profondeur derniere rep", 20, y, 0.5, GREY); y += int(32 * k)
    depth = done.iloc[-1]["knee_angle_deg"] if len(done) else np.nan
    _text(p, "genou " + _fmt(depth), 20, y, 0.7, WHITE, 2); y += int(55 * k)

    # fiabilite : image courante + rep en cours
    if np.isfinite(vis) and vis < 0.5:
        color, msg = RED, "Visibilite faible"
    elif len(active) and str(active.iloc[0].get("quality_flags", "ok")) not in ("ok", "nan"):
        color, msg = ORANGE, str(active.iloc[0]["quality_flags"]).replace(";", ", ")
    elif row is None or not np.isfinite(knee):
        color, msg = RED, "Pose non detectee"
    else:
        color, msg = GREEN, "Mesure fiable"
    cv2.circle(p, (35, y), 11, color, -1, cv2.LINE_AA)
    _text(p, msg, 58, y + 6, 0.55, WHITE)
    if y + 80 < h:
        _text(p, "Mesures 2D indicatives", 20, h - 40, 0.45, GREY)
        _text(p, "Pas un avis medical", 20, h - 18, 0.45, GREY)
    return p


def render(video, angles_csv, reps_csv, out=None):
    video = Path(video)
    out = Path(out) if out else video.with_name(video.stem.replace("_skeleton", "") + "_overlay.mp4")
    df = pd.read_csv(angles_csv).set_index("frame", drop=False)
    try:
        reps = pd.read_csv(reps_csv)
    except pd.errors.EmptyDataError:
        reps = pd.DataFrame()
    n_total = len(reps)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Video vide.")
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w + PANEL_W, h))
    if not writer.isOpened():
        raise RuntimeError("Impossible de creer la video de sortie.")
    i = 0
    while ok:
        row = df.loc[i] if i in df.index else None
        t = float(row["time_s"]) if row is not None else i / fps
        writer.write(np.hstack([frame, build_panel(h, t, row, reps, n_total)]))
        ok, frame = cap.read(); i += 1
    cap.release(); writer.release()
    print("Video avec panneau :", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("angles_csv"); ap.add_argument("reps_csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    render(a.video, a.angles_csv, a.reps_csv, a.out)
