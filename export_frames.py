"""Exporte les images du bas de chaque répétition pour la mesure manuelle (Kinovea).
Usage : python export_frames.py data/input/votre_video.mp4 outputs/votre_video_repetitions.csv
"""
import sys
from pathlib import Path
import cv2
import pandas as pd

video, reps_csv = sys.argv[1], sys.argv[2]
reps = pd.read_csv(reps_csv)
out = Path("outputs") / "bottom_frames"; out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(video)
for _, r in reps.iterrows():
    f = int(r["bottom_frame"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if ok:
        cv2.imwrite(str(out / f"{Path(video).stem}_rep{int(r['rep'])}_frame{f}.png"), img)
print("Images dans", out)
