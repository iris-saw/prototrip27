import argparse
from prototrip.extract import extract
from prototrip.analyze import analyze

p=argparse.ArgumentParser(description="Prototrip27 - pipeline squat")
p.add_argument("video",help="Chemin de la vidéo")
p.add_argument("--out",default="outputs")
p.add_argument("--variant",choices=["lite","full","heavy"],default="lite",help="Taille du modèle MediaPipe")
p.add_argument("--model",default=None,help="Chemin .task (remplace --variant)")
p.add_argument("--manual",default=None,help="CSV de mesures manuelles facultatif")
p.add_argument("--profile",default=None,help="Nom du profil : crée une référence personnelle (1re séance) et un historique dans profiles/")
p.add_argument("--reset-baseline",action="store_true",help="Remplace la référence du profil par cette séance")
a=p.parse_args()
model=a.model or f"models/pose_landmarker_{a.variant}.task"
csv_path=extract(a.video,a.out,model)
analyze(csv_path,a.out,a.manual,a.profile,reset_baseline=a.reset_baseline)
