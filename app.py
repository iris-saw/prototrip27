"""Interface Prototrip27 : analyser une vidéo, relire une séance, suivre l'évolution.

Lancer depuis le dossier du projet (venv activé) :
    streamlit run app.py
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from prototrip import insights  # noqa: E402
from render_overlay import PANEL_W, build_panel  # noqa: E402

st.set_page_config(page_title="Prototrip27", page_icon="🏋️", layout="wide")

DEFAULT_THRESHOLDS = {"knee_mae_deg_max": 5, "hip_mae_deg_max": 8, "back_mae_deg_max": 8, "knee_abs_bias_deg_max": 3}


# ------------------------------------------------------------------ lecture des résultats
def list_sessions(out_dir):
    d = Path(out_dir)
    if not d.exists():
        return []
    files = sorted(d.glob("*_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [f.name[: -len("_summary.json")] for f in files]


def read_csv_safe(path):
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def load_session(out_dir, stem):
    d = Path(out_dir)
    summary = json.loads((d / f"{stem}_summary.json").read_text(encoding="utf-8"))
    return {
        "summary": summary,
        "angles": read_csv_safe(d / f"{stem}_angles.csv"),
        "reps": read_csv_safe(d / f"{stem}_repetitions.csv"),
        "skeleton": d / f"{stem}_skeleton.mp4",
        "manual": read_csv_safe(d / f"{stem}_manual_comparison.csv"),
    }


def read_thresholds():
    try:
        return {**DEFAULT_THRESHOLDS, **json.loads(Path("thresholds.json").read_text(encoding="utf-8"))}
    except (FileNotFoundError, ValueError):
        return DEFAULT_THRESHOLDS


@st.cache_data(show_spinner=False)
def frame_with_panel(video, angles_path, reps_path, index, mtime):
    """Image `index` de la vidéo squelette avec le panneau d'informations à droite."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    angles = pd.read_csv(angles_path).set_index("frame", drop=False)
    reps = read_csv_safe(reps_path)
    row = angles.loc[index] if index in angles.index else None
    t = float(row["time_s"]) if row is not None else 0.0
    panel = build_panel(frame.shape[0], t, row, reps, len(reps))
    return cv2.cvtColor(np.hstack([frame, panel]), cv2.COLOR_BGR2RGB)


def make_playable_video(skeleton, angles_csv, reps_csv):
    """Vidéo avec panneau, ré-encodée en H.264 pour que le navigateur la lise."""
    from render_overlay import render
    raw = render(skeleton, angles_csv, reps_csv)
    try:
        import imageio_ffmpeg
        out = Path(raw).with_name(Path(raw).stem + "_web.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(raw), "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", str(out)],
                       check=True, capture_output=True)
        return out
    except Exception:
        return None


# ------------------------------------------------------------------ barre latérale : nouvelle analyse
st.sidebar.title("Prototrip27")
out_dir = st.sidebar.text_input("Dossier des résultats", "outputs")

with st.sidebar.expander("Analyser une nouvelle vidéo", expanded=not list_sessions(out_dir)):
    upload = st.file_uploader("Vidéo de squat (de profil)", type=["mp4", "mov", "m4v"])
    profile = st.text_input("Profil (facultatif)", value="", help="Crée une référence personnelle à la 1re séance et un historique.")
    variant = st.selectbox("Modèle", ["lite", "full", "heavy"], help="Full et Heavy sont plus lents ; comparez-les à Lite sur la même vidéo.")
    run = st.button("Analyser", type="primary", disabled=upload is None)
    if run and upload is not None:
        from prototrip.analyze import analyze
        from prototrip.extract import extract
        dest = Path("data/input"); dest.mkdir(parents=True, exist_ok=True)
        video_path = dest / Path(upload.name).name
        video_path.write_bytes(upload.getbuffer())
        with st.spinner("Détection de pose et analyse en cours…"):
            try:
                csv_path = extract(str(video_path), out_dir, f"models/pose_landmarker_{variant}.task")
                analyze(csv_path, out_dir, profile=profile.strip() or None)
                st.session_state["selected"] = video_path.stem
                st.success("Analyse terminée.")
            except Exception as exc:  # affichage clair plutôt qu'une trace
                st.error(f"L'analyse a échoué : {exc}")

sessions = list_sessions(out_dir)
default_idx = sessions.index(st.session_state["selected"]) if st.session_state.get("selected") in sessions else 0
stem = st.sidebar.selectbox("Séance à afficher", sessions, index=default_idx if sessions else None) if sessions else None
st.sidebar.caption("Mesures 2D indicatives à partir d'une vidéo de téléphone. Ce n'est pas un dispositif médical.")

st.title("Analyse de squat")
if not stem:
    st.info("Aucun résultat dans ce dossier. Importez une vidéo dans la barre latérale, "
            "ou lancez `python run.py data/input/votre_video.mp4` puis rechargez la page.")
    st.stop()

S = load_session(out_dir, stem)
summary, reps, angles = S["summary"], S["reps"], S["angles"]
temporal = summary.get("temporal_analysis", {})
feedback = summary.get("feedback", [])

tab_session, tab_curves, tab_history, tab_quality = st.tabs(["Séance", "Courbes", "Historique", "Fiabilité et limites"])


def fmt(x, unit="", nd=0):
    return "–" if x is None else f"{x:.{nd}f}{unit}"


# ------------------------------------------------------------------ onglet Séance
with tab_session:
    knee = temporal.get("knee_bottom") or {}
    c = st.columns(4)
    c[0].metric("Répétitions exploitables", f"{temporal.get('repetitions_used', 0)} / {temporal.get('repetitions_total', 0)}")
    c[1].metric("Genou au point bas (médiane)", fmt(knee.get("median"), "°"),
                help="Angle absolu : comptez environ ±8° d'incertitude (validation sur 1 participant).")
    c[2].metric("Variation de profondeur", fmt(knee.get("std"), "°", 1), help="Écart-type du genou au point bas entre répétitions.")
    d, a = temporal.get("descent_s") or {}, temporal.get("ascent_s") or {}
    c[3].metric("Descente / remontée", f"{fmt(d.get('mean'), ' s', 2)} / {fmt(a.get('mean'), ' s', 2)}")

    st.subheader("Retours")
    for f in feedback:
        text = f["message"] + (f"\n\n*Mesure : {f['evidence']}*" if f.get("evidence") else "")
        {"info": st.info, "notice": st.warning, "caution": st.error}.get(f["level"], st.info)(text)

    st.subheader("Relecture image par image")
    skeleton = S["skeleton"]
    if skeleton.exists() and not angles.empty:
        n = int(angles["frame"].max())
        out = Path(out_dir)
        idx = st.slider("Image", 0, n, int(reps["bottom_frame"].iloc[0]) if len(reps) else 0,
                        help="Le panneau montre les mesures de l'image choisie. Les points bas détectés sont dans le tableau.")
        img = frame_with_panel(str(skeleton), str(out / f"{stem}_angles.csv"), str(out / f"{stem}_repetitions.csv"),
                               idx, skeleton.stat().st_mtime)
        if img is not None:
            st.image(img, width="stretch")
        if len(reps):
            cols = st.columns(min(len(reps), 8))
            for i, (_, r) in enumerate(reps.iterrows()):
                if cols[i % len(cols)].button(f"Rép. {int(r['rep'])}", key=f"jump{i}", help=f"Image {int(r['bottom_frame'])}"):
                    st.info(f"Point bas de la répétition {int(r['rep'])} : image {int(r['bottom_frame'])}. "
                            "Déplacez le curseur sur cette image.")
        with st.expander("Vidéo avec panneau (lecture normale)"):
            webm = out / f"{stem}_overlay_web.mp4"
            if st.button("Générer la vidéo", key="gen"):
                with st.spinner("Encodage…"):
                    res = make_playable_video(skeleton, out / f"{stem}_angles.csv", out / f"{stem}_repetitions.csv")
                    if res is None:
                        st.warning("Encodage impossible ici ; la vidéo brute est dans le dossier des résultats "
                                   "(à ouvrir avec VLC).")
            if webm.exists():
                st.video(str(webm))
    else:
        st.caption("Vidéo squelette introuvable : relancez l'analyse pour pouvoir la relire ici.")

    if len(reps):
        st.subheader("Détail par répétition")
        cols = [c for c in ["rep", "bottom_frame", "knee_angle_deg", "hip_angle_deg", "back_inclination_deg",
                            "descent_s", "ascent_s", "rep_duration_s", "bottom_hold_s", "quality_flags"] if c in reps]
        st.dataframe(reps[cols].round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ onglet Courbes
with tab_curves:
    if angles.empty:
        st.info("Pas de données d'angles pour cette séance.")
    else:
        smooth = insights.pd.Series(angles["knee_angle_deg"], dtype=float).rolling(5, center=True, min_periods=1).median()
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(angles["time_s"], angles["knee_angle_deg"], alpha=.35, label="Genou (brut)")
        ax.plot(angles["time_s"], smooth, label="Genou (lissé)")
        if len(reps):
            ax.scatter(reps["bottom_time_s"], reps["knee_angle_deg"], color="crimson", zorder=3, label="Point bas")
        ax.set(xlabel="Temps (s)", ylabel="Angle du genou (°)")
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

        if len(reps) >= 2:
            c1, c2 = st.columns(2)
            med = float(reps["knee_angle_deg"].median()); band = insights.NOISE_FLOOR_DEG["knee"]
            fig, ax = plt.subplots(figsize=(5, 3.4))
            ax.plot(reps["rep"].astype(int), reps["knee_angle_deg"], "o-", color="#4c78a8")
            ax.set_xticks(reps["rep"].astype(int))
            ax.axhspan(med - band, med + band, color="grey", alpha=.2, label=f"bruit de mesure (±{band:.0f}°)")
            ax.set(xlabel="Répétition", ylabel="Genou au point bas (°)", title="Profondeur par répétition")
            ax.legend(fontsize=8); fig.tight_layout(); c1.pyplot(fig); plt.close(fig)
            if "descent_s" in reps:
                fig, ax = plt.subplots(figsize=(5, 3.4))
                ax.bar(reps["rep"].astype(int), reps["descent_s"], label="Descente", color="#f58518")
                ax.bar(reps["rep"].astype(int), reps["ascent_s"].fillna(0), bottom=reps["descent_s"], label="Remontée", color="#54a24b")
                ax.set(xlabel="Répétition", ylabel="Durée (s)", title="Rythme")
                ax.legend(fontsize=8); fig.tight_layout(); c2.pyplot(fig); plt.close(fig)

# ------------------------------------------------------------------ onglet Historique
with tab_history:
    files = sorted(Path("profiles").glob("*_sessions.csv")) if Path("profiles").exists() else []
    if not files:
        st.info("Aucun historique. Lancez une analyse avec un nom de profil (barre latérale, ou "
                "`python run.py video.mp4 --profile participant_01`) : chaque séance y sera ajoutée.")
    else:
        name = st.selectbox("Profil", [f.name[: -len("_sessions.csv")] for f in files])
        hist = pd.read_csv(Path("profiles") / f"{name}_sessions.csv")
        base = insights.load_baseline("profiles", name)
        if base:
            st.caption(f"Référence du {base['created']} : genou {fmt(base['baseline'].get('knee_deg'), '°')}, "
                       f"tronc {fmt(base['baseline'].get('back_deg'), '°')}. "
                       "Les séances ne sont comparables que si elles sont filmées au même endroit, à la même distance "
                       "et à la même hauteur.")
        if len(hist) >= 2:
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.errorbar(range(len(hist)), hist["knee_median_deg"], yerr=hist["knee_std_deg"].fillna(0), marker="o", capsize=3)
            ax.set_xticks(range(len(hist))); ax.set_xticklabels(hist["date"], rotation=20, ha="right", fontsize=8)
            ax.set(ylabel="Genou au point bas (°)", title="Profondeur d'une séance à l'autre (médiane ± écart-type)")
            ax.grid(alpha=.25); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        else:
            st.caption("Une seule séance pour l'instant : l'évolution apparaîtra à partir de la deuxième.")
        st.dataframe(hist.round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ onglet Fiabilité et limites
with tab_quality:
    q = st.columns(4)
    q[0].metric("Pose détectée", f"{(summary.get('pose_detection_rate') or 0) * 100:.0f} %")
    q[1].metric("Images à faible visibilité", summary.get("low_visibility_frames", 0))
    q[2].metric("Changements de côté", summary.get("side_switches", 0))
    q[3].metric("Répétitions signalées", summary.get("repetitions_with_quality_flags", 0))
    if temporal.get("excluded"):
        st.warning("Répétitions écartées des statistiques : " +
                   "; ".join(f"n°{e['rep']} ({e['flags']})" for e in temporal["excluded"]))

    st.subheader("Comparaison avec une mesure manuelle (Kinovea)")
    comp = summary.get("manual_comparison")
    if not comp:
        st.caption("Pas de comparaison pour cette séance. Lancez `python run.py video.mp4 --manual public_results/kinovea_reference.csv`.")
    else:
        th = read_thresholds()
        rows = []
        for label, mae, lim in (("Genou", comp.get("knee_mae_deg"), th["knee_mae_deg_max"]),
                                ("Hanche", comp.get("hip_mae_deg"), th["hip_mae_deg_max"]),
                                ("Tronc", comp.get("back_mae_deg"), th["back_mae_deg_max"])):
            if mae is not None:
                rows.append({"Angle": label, "Écart moyen (°)": round(mae, 1), "Seuil fixé (°)": lim,
                             "Seuil atteint": "oui" if mae <= lim else "non"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        bias = comp.get("knee_bias_deg")
        if bias is not None:
            ok = abs(bias) <= th["knee_abs_bias_deg_max"]
            (st.success if ok else st.warning)(
                f"Biais du genou (Python − manuel) : {bias:+.1f}° pour un seuil de ±{th['knee_abs_bias_deg_max']}°. "
                f"Calculé sur {comp.get('matched_repetitions')} répétitions.")
        st.caption("Les seuils viennent de `thresholds.json` s'il existe, sinon des valeurs fixées à l'avance dans le dossier.")

    st.subheader("Limites")
    st.markdown(
        "- Mesures **2D** depuis un seul plan de vue : pas de rotation, pas de genou qui rentre vers l'intérieur.\n"
        "- Les angles absolus peuvent être décalés (validation sur un seul participant : environ 8° au genou et 11° à la hanche). "
        "Les écarts **entre répétitions** sont plus fiables que les valeurs absolues.\n"
        "- Les tendances décrivent un changement observable du mouvement, pas de la fatigue.\n"
        "- Outil d'aide à la décision, pas un dispositif médical : il ne diagnostique rien.")
