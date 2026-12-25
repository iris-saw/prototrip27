from pathlib import Path
import urllib.request

def model_url(variant="lite"):
    return ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            f"pose_landmarker_{variant}/float16/1/pose_landmarker_{variant}.task")

def variant_from_path(model_path):
    name = Path(model_path).name
    for v in ("heavy", "full", "lite"):
        if v in name:
            return v
    return "lite"

MODEL_URL = model_url("lite")

def ensure_model(model_path="models/pose_landmarker_lite.task"):
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    MODEL_URL = model_url(variant_from_path(path))
    print(f"Téléchargement du modèle : {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, path)
    except Exception as exc:
        raise RuntimeError(
            f"Téléchargement impossible ({exc}). Télécharge le fichier .task depuis : "
            f"{MODEL_URL} puis place-le ici : {path.resolve()}"
        ) from exc
    if path.stat().st_size < 1_000_000:
        path.unlink(missing_ok=True)
        raise RuntimeError("Le fichier modèle téléchargé semble incomplet.")
    return str(path)

def create_landmarker(model_path, running_mode):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    mode = (vision.RunningMode.VIDEO if running_mode == "VIDEO"
            else vision.RunningMode.IMAGE)
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)
