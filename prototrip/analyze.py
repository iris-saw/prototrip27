import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from . import insights
from .geometry import angle, inclination_from_vertical

SIDES = ["left", "right"]

def _point(row, name):
    return np.array([row[f"{name}_x"], row[f"{name}_y"]], dtype=float)


def calculate_angles(df):
    records = []

    for _, r in df.iterrows():
        candidates = []

        for side in SIDES:
            names = [
                f"{side}_shoulder",
                f"{side}_hip",
                f"{side}_knee",
                f"{side}_ankle"
            ]

            vis = np.array(
                [r.get(f"{n}_visibility", np.nan) for n in names],
                dtype=float
            )

            valid_vis = vis[np.isfinite(vis)]

            score = (
                float(np.min(valid_vis))
                if len(valid_vis) == len(names)
                else 0.0
            )

            candidates.append((score, side))

        # On conserve la sélection du côté le plus visible
        best_score, side = max(candidates)

        sh, hi, kn, an = [
            f"{side}_{x}"
            for x in ("shoulder", "hip", "knee", "ankle")
        ]

        try:
            knee = angle(_point(r, hi), _point(r, kn), _point(r, an))
            hip = angle(_point(r, sh), _point(r, hi), _point(r, kn))
            back = inclination_from_vertical(
                _point(r, hi),
                _point(r, sh)
            )
        except (KeyError, ValueError):
            knee = hip = back = np.nan

        records.append((knee, hip, back, side, best_score))

    out = df.copy()

    out[
        [
            "knee_angle_deg",
            "hip_angle_deg",
            "back_inclination_deg",
            "selected_side",
            "selected_side_min_visibility"
        ]
    ] = records

    return out


def smooth_series(x, window=5):
    """Médiane glissante centrée : enlève les pics isolés sans écraser le creux du squat."""
    return pd.Series(x, dtype=float).rolling(window, center=True, min_periods=1).median()


def detect_reps(df, min_amplitude=25.0, depth_fraction=0.6, exit_fraction=0.25,
                low_threshold=None, standing_threshold=None, smooth_window=5,
                visibility_threshold=0.5):
    """Détecte les répétitions complètes et signale les répétitions incomplètes.

    Le détecteur attend d'abord d'observer une position haute (debout). Ainsi,
    un mouvement déjà commencé au lancement de la vidéo n'est pas compté.
    Les répétitions qui atteignent le bas mais ne reviennent pas debout avant
    la fin du clip sont conservées avec incomplete=True.
    """
    df = df.copy()
    df["knee_angle_smooth_deg"] = smooth_series(
        df["knee_angle_deg"], smooth_window
    ).values
    sm = df["knee_angle_smooth_deg"]
    finite = sm.dropna()
    if finite.empty:
        return pd.DataFrame()

    if low_threshold is not None and standing_threshold is not None:
        low = float(low_threshold)
        stand_in = stand_out = float(standing_threshold)
    else:
        top = float(np.percentile(finite, 95))
        bot = float(np.percentile(finite, 5))
        amplitude = top - bot
        if amplitude < min_amplitude:
            return pd.DataFrame()
        low = top - depth_fraction * amplitude
        stand_in = stand_out = top - exit_fraction * amplitude

    reps = []
    # On n'autorise pas de répétition tant qu'une position haute n'a pas
    # réellement été observée dans la vidéo.
    state = "waiting_for_standing"
    current = []
    rep_no = 0
    last_i = None

    def close(end_i, incomplete):
        nonlocal rep_no
        if not current:
            return
        rep_no += 1
        segment = df.loc[current]
        bottom_idx = segment["knee_angle_smooth_deg"].idxmin()
        sides = segment["selected_side"].dropna().astype(str)
        side_switches = int((sides != sides.shift()).sum() - 1) if len(sides) else 0
        vis = pd.to_numeric(
            segment.get("selected_side_min_visibility", pd.Series(index=segment.index, dtype=float)),
            errors="coerce"
        )
        min_vis = float(vis.min()) if vis.notna().any() else float("nan")
        bottom_vis = float(df.loc[bottom_idx, "selected_side_min_visibility"])
        quality_flags = []
        if not np.isfinite(min_vis) or min_vis < visibility_threshold:
            quality_flags.append("low_visibility")
        if side_switches > 0:
            quality_flags.append("side_changed")
        if incomplete:
            quality_flags.append("incomplete_at_video_end")

        reps.append({
            "rep": rep_no,
            "start_time_s": float(df.loc[current[0], "time_s"]),
            "bottom_time_s": float(df.loc[bottom_idx, "time_s"]),
            "end_time_s": float(df.loc[end_i, "time_s"]),
            "duration_frames": int(len(current)),
            "knee_angle_deg": float(df.loc[bottom_idx, "knee_angle_deg"]),
            "knee_angle_smooth_deg": float(df.loc[bottom_idx, "knee_angle_smooth_deg"]),
            "hip_angle_deg": float(df.loc[bottom_idx, "hip_angle_deg"]),
            "back_inclination_deg": float(df.loc[bottom_idx, "back_inclination_deg"]),
            "bottom_frame": int(df.loc[bottom_idx, "frame"]),
            "selected_side": str(df.loc[bottom_idx, "selected_side"]),
            "min_visibility": min_vis,
            "bottom_visibility": bottom_vis,
            "side_switches_during_rep": side_switches,
            "quality_flags": ";".join(quality_flags) if quality_flags else "ok",
            "incomplete": bool(incomplete),
        })

    for i, a in sm.items():
        if not np.isfinite(a):
            continue
        last_i = i
        if state == "waiting_for_standing":
            if a >= stand_in:
                state = "standing"
        elif state == "standing":
            if a < stand_in:
                state = "descending"
                current = [i]
        elif state == "descending":
            current.append(i)
            if a <= low:
                state = "bottom"
            elif a >= stand_out:
                # Mouvement trop peu profond : on ne le compte pas comme rep.
                state = "standing"
                current = []
        elif state == "bottom":
            current.append(i)
            if a > stand_out:
                close(i, False)
                state = "standing"
                current = []

    if state == "bottom" and current and last_i is not None:
        close(last_i, True)

    return pd.DataFrame(reps)

def analyze(csv_path, output_dir="outputs", manual_csv=None, profile=None,
            profile_dir="profiles", reset_baseline=False, now=None):
    source=Path(csv_path); out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(source)
    if df.empty: raise ValueError("Le CSV ne contient aucune image.")
    df=calculate_angles(df)
    # Fill tiny gaps only for plotting; do not fabricate missing pose detections.
    reps=detect_reps(df)
    reps=insights.add_timing(reps, df)
    stem=source.stem.replace("_landmarks","")
    angles_csv=out/f"{stem}_angles.csv"; reps_csv=out/f"{stem}_repetitions.csv"
    df.to_csv(angles_csv,index=False); reps.to_csv(reps_csv,index=False)
    valid=df["knee_angle_deg"].dropna()
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(df["time_s"],df["knee_angle_deg"],label="Angle du genou (brut)",alpha=.5)
    if "knee_angle_smooth_deg" in reps.columns and len(reps):
        sm=smooth_series(df["knee_angle_deg"]).values
        ax.plot(df["time_s"],sm,label="Lissé")
        ax.scatter(reps["bottom_time_s"],reps["knee_angle_deg"],color="red",zorder=3,label="Bas de rep")
    ax.set(xlabel="Temps (s)",ylabel="Angle (degrés)",title="Évolution de l'angle du genou")
    ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
    plot_path=out/f"{stem}_angles.png"
    for k in range(1, 100):
        try:
            fig.savefig(plot_path,dpi=160); break
        except OSError:  # fichier ouvert dans une visionneuse (Windows)
            plot_path=out/f"{stem}_angles_{k}.png"
    plt.close(fig)
    side_switches=int((df["selected_side"].dropna()!=df["selected_side"].dropna().shift()).sum()-1) if df["selected_side"].notna().any() else 0
    low_vis_frames=int((df["selected_side_min_visibility"]<0.5).sum())

    summary = {
        "video_csv": str(source),
        "frames": int(len(df)),
        "side_switches": max(side_switches,0),
        "low_visibility_frames": low_vis_frames,
        "pose_detection_rate": (
            float(df["pose_detected"].mean())
            if "pose_detected" in df else None
        ),
        "valid_knee_frames": int(valid.size),
        "repetitions_detected": int(len(reps)),
        "complete_repetitions_detected": int((~reps["incomplete"]).sum()) if len(reps) else 0,
        "incomplete_repetitions_detected": int(reps["incomplete"].sum()) if len(reps) else 0,
        "repetitions_with_quality_flags": int((reps["quality_flags"] != "ok").sum()) if len(reps) else 0,
        "repetitions_with_side_switches": int((reps["side_switches_during_rep"] > 0).sum()) if len(reps) else 0,

        # Statistiques sur toutes les images : conservées pour référence
        "mean_knee_angle_all_frames_deg": (
            float(valid.mean()) if len(valid) else None
        ),
        "minimum_knee_angle_all_frames_deg": (
            float(valid.min()) if len(valid) else None
        ),

        # Statistiques calculées au point bas de chaque répétition
        "bottom_knee_angle_mean_deg": (
            float(reps["knee_angle_deg"].mean()) if len(reps) else None
        ),
        "bottom_knee_angle_std_deg": (
            float(reps["knee_angle_deg"].std()) if len(reps) > 1 else None
        ),
        "bottom_hip_angle_mean_deg": (
            float(reps["hip_angle_deg"].mean()) if len(reps) else None
        ),
        "bottom_back_inclination_mean_deg": (
            float(reps["back_inclination_deg"].mean()) if len(reps) else None
        ),

        "warning": (
            "Mesures 2D indicatives, sensibles au cadrage, "
            "à l'occlusion et à la perspective. "
            "Ne constituent pas un avis médical."
        )
    }


    if manual_csv:
        manual = pd.read_csv(manual_csv)

        required = {"bottom_frame", "knee_deg"}

        if not required.issubset(manual.columns):
            raise ValueError(
                "Le CSV manuel doit contenir les colonnes "
                "bottom_frame,knee_deg. "
                "Les colonnes hip_deg et back_deg sont facultatives."
            )

        if len(reps) and len(manual):
            merged = reps.merge(
                manual,
                on="bottom_frame",
                how="inner",
                suffixes=("_python", "_manual")
            )

            if len(merged):
                # Erreur signée : Python - mesure manuelle
                knee_errors = (
                    merged["knee_angle_deg"] - merged["knee_deg"]
                )

                comparison = {
                    "matched_repetitions": int(len(merged)),
                    "knee_mae_deg": float(knee_errors.abs().mean()),
                    "knee_bias_deg": float(knee_errors.mean()),
                    "knee_error_std_deg": (
                        float(knee_errors.std(ddof=1))
                        if len(knee_errors) > 1 else None
                    ),
                    "knee_max_abs_error_deg": float(
                        knee_errors.abs().max()
                    )
                }

                if "hip_deg" in merged.columns:
                    hip_errors = (
                        merged["hip_angle_deg"] - merged["hip_deg"]
                    )
                    comparison["hip_mae_deg"] = float(
                        hip_errors.abs().mean()
                    )
                    comparison["hip_bias_deg"] = float(
                        hip_errors.mean()
                    )

                if "back_deg" in merged.columns:
                    back_errors = (
                        merged["back_inclination_deg"] - merged["back_deg"]
                    )
                    comparison["back_mae_deg"] = float(
                        back_errors.abs().mean()
                    )
                    comparison["back_bias_deg"] = float(
                        back_errors.mean()
                    )

                summary["manual_comparison"] = comparison

                merged["knee_error_deg"] = knee_errors
                merged["knee_abs_error_deg"] = knee_errors.abs()

                merged.to_csv(
                    out / f"{stem}_manual_comparison.csv",
                    index=False
                )
            else:
                summary["manual_comparison"] = {
                    "matched_repetitions": 0,
                    "warning": "Aucune image commune entre les mesures Python et manuelles."
                }

    # --- Analyse temporelle, retours explicables, référence personnelle et historique
    now = now or datetime.now().strftime("%Y-%m-%d %H:%M")
    sess = insights.session_summary(reps)
    baseline = insights.load_baseline(profile_dir, profile) if profile else None
    feedback = insights.make_feedback(reps, sess, baseline if not reset_baseline else None)
    summary["temporal_analysis"] = insights.clean(sess)
    summary["feedback"] = insights.clean(feedback)
    feedback_path = out / f"{stem}_feedback.txt"
    feedback_path.write_text(insights.feedback_text(feedback), encoding="utf-8")
    if profile and sess["repetitions_used"] > 0:
        created = None
        if baseline is None or reset_baseline:
            created = insights.save_baseline(profile_dir, profile, sess, source, now)
        sessions_file = insights.append_session(profile_dir, profile, sess, source, now)
        summary["profile"] = insights.clean({
            "name": profile, "baseline_created_now": bool(created),
            "baseline_date": (created or baseline)["created"], "sessions_file": str(sessions_file)})
    elif profile:
        summary["profile"] = {"name": profile, "note": "Aucune répétition exploitable : référence et historique non modifiés."}

    (out / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"Angles : {angles_csv}\n"
        f"Répétitions : {reps_csv}\n"
        f"Graphique : {plot_path}\n"
        f"Retours : {feedback_path}"
    )
    print("\n" + insights.feedback_text(feedback))

    return summary


def main():
    p=argparse.ArgumentParser(description="Analyse biomécanique indicative d'un squat")
    p.add_argument("csv"); p.add_argument("--out",default="outputs"); p.add_argument("--manual")
    p.add_argument("--profile"); p.add_argument("--reset-baseline",action="store_true")
    a=p.parse_args(); analyze(a.csv,a.out,a.manual,a.profile,reset_baseline=a.reset_baseline)
if __name__=="__main__": main()
