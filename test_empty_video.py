"""Test d'intégration : vidéo noire sans personne. Nécessite le modèle .task."""
import tempfile
from pathlib import Path
import cv2
import pandas as pd
from prototrip.extract import extract

def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        video = tmp / "blank.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640,480))
        if not writer.isOpened():
            raise RuntimeError("Impossible de créer la vidéo de test.")
        for _ in range(20):
            writer.write(255 * __import__("numpy").ones((480,640,3), dtype="uint8"))
        writer.release()
        csv_path = extract(str(video), str(tmp / "out"))
        df = pd.read_csv(csv_path)
        assert len(df) == 20, f"20 images attendues, {len(df)} obtenues"
        assert int(df["pose_detected"].sum()) == 0, "Une pose a été détectée dans une vidéo sans personne"
        print("OK : vidéo vide traitée, aucune pose détectée.")
if __name__ == "__main__":
    main()
