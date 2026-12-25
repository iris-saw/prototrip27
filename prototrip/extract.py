import argparse, csv
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from .pose import ensure_model, create_landmarker

# MediaPipe Pose landmark indices
POINTS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}

def extract(video_path, output_dir="outputs", model_path="models/pose_landmarker_lite.task"):
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video}")
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    model = ensure_model(model_path)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("OpenCV ne peut pas ouvrir cette vidéo.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    annotated_path = out / f"{video.stem}_skeleton.mp4"
    csv_path = out / f"{video.stem}_landmarks.csv"
    writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Impossible de créer la vidéo annotée (codec MP4).")
    rows = []
    frame_idx = 0
    with create_landmarker(model, "VIDEO") as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok: break
            fh, fw = frame.shape[:2]  # taille réelle de l'image décodée (pas celle du conteneur)
            timestamp_ms = int(frame_idx * 1000 / fps)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, timestamp_ms)
            row = {"frame": frame_idx, "time_s": frame_idx/fps, "pose_detected": 0}
            if result.pose_landmarks:
                row["pose_detected"] = 1
                lm = result.pose_landmarks[0]
                for name, idx in POINTS.items():
                    p = lm[idx]
                    row[f"{name}_x"] = p.x * fw
                    row[f"{name}_y"] = p.y * fh
                    row[f"{name}_visibility"] = getattr(p, "visibility", 1.0)
                # Draw the detected skeleton using the official connections.
                from mediapipe.tasks.python.vision import drawing_utils
                from mediapipe.tasks.python.vision import drawing_styles
                drawing_utils.draw_landmarks(
                    frame, lm,
                    mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS,
                    drawing_styles.get_default_pose_landmarks_style()
                )
                cv2.putText(frame, "POSE DETECTEE", (20,35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0,220,0), 2)
            else:
                for name in POINTS:
                    row[f"{name}_x"] = np.nan; row[f"{name}_y"] = np.nan
                    row[f"{name}_visibility"] = 0.0
                cv2.putText(frame, "AUCUNE POSE", (20,35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0,0,255), 2)
            rows.append(row)
            writer.write(frame)
            frame_idx += 1
    cap.release(); writer.release()
    import pandas as pd
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    detected = sum(r["pose_detected"] for r in rows)
    print(f"Images analysées : {frame_idx}; poses détectées : {detected} ({detected/max(frame_idx,1):.1%})")
    print(f"Vidéo annotée : {annotated_path}")
    print(f"Landmarks CSV : {csv_path}")
    return str(csv_path)

def main():
    p=argparse.ArgumentParser(description="Extraction des articulations avec MediaPipe Tasks")
    p.add_argument("video"); p.add_argument("--out",default="outputs")
    p.add_argument("--model",default="models/pose_landmarker_lite.task")
    a=p.parse_args(); extract(a.video,a.out,a.model)
if __name__=="__main__": main()
