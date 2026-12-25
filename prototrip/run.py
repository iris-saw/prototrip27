import argparse
from prototrip.extract import extract
from prototrip.analyze import analyze

p=argparse.ArgumentParser(description="Prototrip27 - pipeline squat")
p.add_argument("video",help="Chemin de la vidéo")
p.add_argument("--out",default="outputs")
p.add_argument("--model",default="models/pose_landmarker_lite.task")
p.add_argument("--manual",default=None,help="CSV de mesures manuelles facultatif")
a=p.parse_args()
csv_path=extract(a.video,a.out,a.model)
analyze(csv_path,a.out,a.manual)
