"""Analyse temporelle, référence personnelle et retours explicables.

Principe : ces fonctions comparent surtout des répétitions ENTRE ELLES (même vidéo, ou séances filmées
de la même façon). Le biais systématique de la mesure (environ -8° sur le genou et -11° sur la hanche
dans la validation sur la vidéo de validation) s'annule alors ; seul le bruit compte, d'où NOISE_FLOOR_DEG.
Rien ici ne mesure la fatigue ni ne pose de diagnostic : on décrit des changements observables.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Écart-type de l'erreur Python - Kinovea (sur la vidéo de validation [vidéo test], 1 participant, 6 répétitions) : 2,8 / 4,8 / 2,4.
# Valeurs arrondies, à mettre à jour quand il y aura plus de participants.
NOISE_FLOOR_DEG = {"knee": 3.0, "hip": 5.0, "back": 3.0}
# Erreur absolue moyenne (MAE) de la même validation : 8,3 / 10,9 / 1,8.
ABSOLUTE_UNCERTAINTY_DEG = {"knee": 8.3, "hip": 10.9, "back": 1.8}

REL_DURATION_CHANGE = 0.20   # variation de durée considérée comme notable (20 %)
DURATION_CV_LIMIT = 0.25     # irrégularité de rythme (coefficient de variation)


# ---------------------------------------------------------------- temps par répétition
def add_timing(reps, df=None, window=5, margin=None):
    """Ajoute descent_s, ascent_s, rep_duration_s, tempo_ratio et bottom_hold_s.

    Les débuts et fins de répétition sont les passages de seuil de detect_reps : ce sont des durées
    entre ces passages, pas la durée totale du mouvement. Une répétition incomplète (vidéo coupée en
    bas) n'a ni remontée ni durée totale (NaN).
    """
    if reps is None or len(reps) == 0:
        return reps
    margin = NOISE_FLOOR_DEG["knee"] if margin is None else margin
    r = reps.copy()
    inc = r["incomplete"].astype(bool) if "incomplete" in r else pd.Series(False, index=r.index)
    r["descent_s"] = r["bottom_time_s"] - r["start_time_s"]
    r["ascent_s"] = (r["end_time_s"] - r["bottom_time_s"]).where(~inc)
    r["rep_duration_s"] = (r["end_time_s"] - r["start_time_s"]).where(~inc)
    r["tempo_ratio"] = (r["ascent_s"] / r["descent_s"]).where(r["descent_s"] > 0)

    holds = [np.nan] * len(r)
    if df is not None and {"time_s", "knee_angle_deg"} <= set(df.columns) and len(df) > 1:
        t = df["time_s"].to_numpy(float)
        sm = pd.Series(df["knee_angle_deg"], dtype=float).rolling(window, center=True, min_periods=1).median().to_numpy()
        dt = float(np.median(np.diff(t)))
        for i, (_, row) in enumerate(r.iterrows()):
            seg = sm[(t >= row["start_time_s"]) & (t <= row["end_time_s"]) & np.isfinite(sm)]
            if seg.size:
                holds[i] = float((seg <= seg.min() + margin).sum() * dt)
    r["bottom_hold_s"] = holds
    return r


# ---------------------------------------------------------------- synthèse de séance
def _usable(reps):
    if len(reps) == 0 or "quality_flags" not in reps:
        return reps
    return reps[reps["quality_flags"] == "ok"]


def _stat(x):
    x = pd.Series(x, dtype=float).dropna()
    if x.empty:
        return {"n": 0, "median": None, "mean": None, "std": None}
    return {"n": int(len(x)), "median": float(x.median()), "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else None}


def _trend(values):
    """Variation totale ajustée (première -> dernière répétition) ; None si moins de 4 valeurs."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() < 4:
        return None
    idx = np.arange(len(v))[ok]
    slope = np.polyfit(idx, v[ok], 1)[0]
    return float(slope * (idx.max() - idx.min()))


def session_summary(reps):
    n = int(len(reps))
    used = _usable(reps)
    excluded = []
    if n and len(used) < n:
        for _, row in reps.drop(used.index).iterrows():
            excluded.append({"rep": int(row["rep"]), "flags": str(row["quality_flags"])})
    out = {"repetitions_total": n, "repetitions_used": int(len(used)), "excluded": excluded}
    if len(used) == 0:
        return out
    out.update({
        "knee_bottom": _stat(used["knee_angle_deg"]),
        "hip_bottom": _stat(used["hip_angle_deg"]),
        "back_bottom": _stat(used["back_inclination_deg"]),
    })
    for col in ("descent_s", "ascent_s", "rep_duration_s", "bottom_hold_s"):
        out[col] = _stat(used[col]) if col in used else _stat([])
    dur = out["rep_duration_s"]
    out["rep_duration_cv"] = (dur["std"] / dur["mean"]) if dur["std"] and dur["mean"] else None
    out["trend_total_change"] = {
        "knee_deg": _trend(used["knee_angle_deg"]),
        "back_deg": _trend(used["back_inclination_deg"]),
        "rep_duration_s": _trend(used["rep_duration_s"]) if "rep_duration_s" in used else None,
    }
    return out


# ---------------------------------------------------------------- retours explicables
def _fb(topic, level, message, evidence=""):
    return {"topic": topic, "level": level, "message": message, "evidence": evidence}


def make_feedback(reps, summary, baseline=None, noise=None):
    """Liste de retours ; chacun cite la mesure qui le justifie (champ evidence)."""
    noise = noise or NOISE_FLOOR_DEG
    fb = []
    disclaimer = _fb(
        "limits", "info",
        "Mesure 2D à partir d'une vidéo de téléphone. Dans la validation (1 participant), l'écart absolu "
        f"était d'environ {ABSOLUTE_UNCERTAINTY_DEG['knee']:.0f}° au genou et {ABSOLUTE_UNCERTAINTY_DEG['hip']:.0f}° "
        "à la hanche : comparez les répétitions entre elles plutôt que de vous fier à une valeur absolue. "
        "Ce n'est pas un avis médical.")
    n, m = summary["repetitions_total"], summary["repetitions_used"]
    if n == 0:
        return [_fb("reliability", "caution",
                    "Aucune répétition détectée. Vérifiez que le squat est filmé de profil, en pied, "
                    "avec une amplitude suffisante.", "0 répétition"), disclaimer]
    if summary["excluded"]:
        motifs = "; ".join(f"rép. {e['rep']} : {e['flags']}" for e in summary["excluded"])
        fb.append(_fb("reliability", "caution",
                      f"{len(summary['excluded'])} répétition(s) sur {n} écartée(s) de l'analyse. Refilmez avec le corps "
                      "entier visible et toujours le même côté face à la caméra.", motifs))
    if m == 0:
        return fb + [disclaimer]
    if m < 3:
        fb.append(_fb("sample", "info",
                      f"Seulement {m} répétition(s) exploitable(s) : les écarts entre répétitions ne sont "
                      "pas interprétables avant 3.", f"{m} répétition(s) exploitable(s)"))
        return fb + [disclaimer]

    used = _usable(reps)

    def consistency(key, col, floor, topic, title):
        s = summary[key]
        std, med = s["std"], s["median"]
        if std is None:
            return
        if std <= floor:
            fb.append(_fb(f"{topic}_consistency", "info",
                          f"{title} régulière : l'angle varie de {std:.1f}° (écart-type) entre les "
                          f"répétitions, dans le bruit de mesure (≈{floor:.0f}°).",
                          f"écart-type {std:.1f}° sur {s['n']} répétitions"))
        else:
            fb.append(_fb(f"{topic}_consistency", "notice",
                          f"{title} irrégulière : l'angle varie de {std:.1f}° (écart-type) entre les "
                          f"répétitions, au-dessus du bruit de mesure (≈{floor:.0f}°).",
                          f"écart-type {std:.1f}° sur {s['n']} répétitions"))
        for _, row in used.iterrows():
            dev = float(row[col]) - med
            if abs(dev) > 2 * floor:
                if topic == "depth":
                    sens = "moins profonde (genou plus tendu)" if dev > 0 else "plus profonde (genou plus fléchi)"
                else:
                    sens = "plus penché" if dev > 0 else "plus droit"
                fb.append(_fb(f"{topic}_outlier", "notice",
                              f"Répétition {int(row['rep'])} : {sens} que la médiane ({dev:+.0f}°).",
                              f"{float(row[col]):.0f}° contre une médiane de {med:.0f}°"))

    consistency("knee_bottom", "knee_angle_deg", noise["knee"], "depth", "Profondeur")
    consistency("back_bottom", "back_inclination_deg", noise["back"], "trunk", "Inclinaison du tronc")

    tr = summary["trend_total_change"]
    if tr["knee_deg"] is not None and abs(tr["knee_deg"]) > 2 * noise["knee"]:
        sens = "moins profond" if tr["knee_deg"] > 0 else "plus profond"
        fb.append(_fb("depth_trend", "notice",
                      f"La profondeur évolue : l'angle du genou au point bas change de {tr['knee_deg']:+.0f}° entre la "
                      f"première et la dernière répétition ({sens}). C'est un changement observable du mouvement, "
                      "pas une mesure de fatigue.", f"tendance ajustée sur {m} répétitions"))
    if tr["back_deg"] is not None and abs(tr["back_deg"]) > 2 * noise["back"]:
        sens = "plus penché" if tr["back_deg"] > 0 else "plus droit"
        fb.append(_fb("trunk_trend", "notice",
                      f"L'inclinaison du tronc change de {tr['back_deg']:+.0f}° entre la première et la dernière "
                      f"répétition ({sens}).", f"tendance ajustée sur {m} répétitions"))

    dur = summary.get("rep_duration_s", {})
    if dur.get("n", 0) >= 3 and summary.get("rep_duration_cv") is not None:
        cv = summary["rep_duration_cv"]
        if cv > DURATION_CV_LIMIT:
            fb.append(_fb("rhythm", "notice", f"Rythme irrégulier : la durée d'une répétition varie de {cv * 100:.0f} %.",
                          f"coefficient de variation {cv * 100:.0f} %"))
        else:
            fb.append(_fb("rhythm", "info", f"Rythme régulier : la durée d'une répétition varie de {cv * 100:.0f} %.",
                          f"coefficient de variation {cv * 100:.0f} %"))
        dchg = tr["rep_duration_s"]
        if dchg is not None and dur["mean"] and abs(dchg) / dur["mean"] > REL_DURATION_CHANGE:
            fb.append(_fb("rhythm_trend", "notice",
                          f"Les répétitions deviennent {'plus lentes' if dchg > 0 else 'plus rapides'} "
                          f"(≈{dchg / dur['mean'] * 100:+.0f} % entre la première et la dernière).",
                          f"durée moyenne {dur['mean']:.2f} s"))
    d, a, h = summary["descent_s"], summary["ascent_s"], summary["bottom_hold_s"]
    if d["n"] and a["n"]:
        txt = f"Descente {d['mean']:.2f} s en moyenne, remontée {a['mean']:.2f} s"
        if h["n"]:
            txt += f", environ {h['mean']:.2f} s passées près du point bas"
        fb.append(_fb("tempo", "info", txt + ".", "durées entre passages de seuil"))

    if baseline:
        b = baseline["baseline"]
        pairs = (("knee_deg", summary["knee_bottom"]["median"], "profondeur", 2 * noise["knee"]),
                 ("back_deg", summary["back_bottom"]["median"], "inclinaison du tronc", 2 * noise["back"]))
        for key, now_val, label, tol in pairs:
            if b.get(key) is None or now_val is None:
                continue
            diff = now_val - b[key]
            lvl = "info" if abs(diff) <= tol else "notice"
            word = "comparable à" if abs(diff) <= tol else "différente de"
            fb.append(_fb(f"baseline_{key}", lvl,
                          f"Par rapport à votre référence ({baseline.get('created', '?')}) : {label} {word} la référence "
                          f"({diff:+.1f}°). Valable seulement si la vidéo est filmée au même endroit, à la même "
                          "distance et à la même hauteur.", f"{now_val:.0f}° contre {b[key]:.0f}°"))
    return fb + [disclaimer]


def feedback_text(feedback):
    mark = {"info": "[i]", "notice": "[!]", "caution": "[!!]"}
    lines = []
    for f in feedback:
        lines.append(f"{mark.get(f['level'], '[i]')} {f['message']}")
        if f.get("evidence"):
            lines.append(f"      mesure : {f['evidence']}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- référence personnelle et historique
def _slug(name):
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def baseline_from_summary(summary):
    g = lambda k: summary[k]["median"] if summary.get(k) else None
    return {"knee_deg": g("knee_bottom"), "hip_deg": g("hip_bottom"), "back_deg": g("back_bottom"),
            "descent_s": g("descent_s"), "ascent_s": g("ascent_s"), "n_reps": summary["repetitions_used"]}


def load_baseline(profile_dir, name):
    p = Path(profile_dir) / f"{_slug(name)}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_baseline(profile_dir, name, summary, video, now):
    d = Path(profile_dir); d.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "created": now, "source_video": str(video), "baseline": baseline_from_summary(summary)}
    (d / f"{_slug(name)}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def append_session(profile_dir, name, summary, video, now):
    d = Path(profile_dir); d.mkdir(parents=True, exist_ok=True)
    path = d / f"{_slug(name)}_sessions.csv"
    row = {
        "date": now, "video": str(video),
        "repetitions_total": summary["repetitions_total"], "repetitions_used": summary["repetitions_used"],
        "knee_median_deg": summary["knee_bottom"]["median"], "knee_std_deg": summary["knee_bottom"]["std"],
        "hip_median_deg": summary["hip_bottom"]["median"], "back_median_deg": summary["back_bottom"]["median"],
        "descent_mean_s": summary["descent_s"]["mean"], "ascent_mean_s": summary["ascent_s"]["mean"],
        "rep_duration_mean_s": summary["rep_duration_s"]["mean"],
        "knee_trend_deg": summary["trend_total_change"]["knee_deg"],
        "duration_trend_s": summary["trend_total_change"]["rep_duration_s"],
    }
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


def clean(obj):
    """Rend un objet sérialisable en JSON (NaN -> None, types numpy -> types Python)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
