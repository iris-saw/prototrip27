# Prototrip27 — analyse 2D du squat

Prototype de recherche : vidéo de profil → pose MediaPipe → angles 2D → répétitions → CSV, graphique et résumé.

> **Limites importantes.** Ce prototype n'est ni un dispositif médical ni un outil de prévention des blessures. Les angles issus d'une vidéo monoculaire sont des estimations 2D : ils dépendent du cadrage, de la perspective, de la visibilité des articulations et de la qualité de détection. Ils ne mesurent pas directement les forces, la mobilité ou la technique dans les trois dimensions. Un angle de genou seul ne permet pas de conclure qu'un squat est « bon » ou « mauvais ».

## 1. Environnement conseillé

Le terminal utilisé dans le premier essai est sous Python 3.13. MediaPipe 0.10.14 n'y était pas disponible. Le projet utilise l'API MediaPipe Tasks, pas l'ancienne API `mp.solutions`.

- Python 3.11 ou 3.12 est le choix le plus prudent pour reproduire l'environnement.
- Python 3.13 peut fonctionner avec les versions récentes de MediaPipe, mais dépend des roues binaires disponibles sur ta machine.
- Linux, macOS ou Windows avec une webcam/vidéo lisible par OpenCV.

## 2. Installation

Depuis le dossier du projet, crée un environnement virtuel :

python -m venv .venv

Active ensuite l'environnement selon ton système :

Windows (PowerShell) :

.venv\Scripts\Activate.ps1

Linux / macOS :

source .venv/bin/activate

Mets à jour pip et installe les dépendances :

python -m pip install --upgrade pip
pip install -r requirements.txt

Si mediapipe échoue sous Python 3.13, crée un environnement Python 3.11 ou 3.12, puis recommence. N'utilise pas --break-system-packages dans un environnement Python système.

## 3. Modèle MediaPipe

Au premier lancement, le script tente de télécharger automatiquement le modèle Pose Landmarker Lite dans `models/pose_landmarker_lite.task`.

Si le réseau bloque le téléchargement (par exemple erreur proxy/403), téléchargez ce fichier depuis l'URL officielle et place-le au chemin indiqué :

https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task

Le fichier modèle n'est pas inclus dans le dépôt.

## 4. Lancer le prototype

Place une vidéo dans `data/input/`, filmée de profil, corps entier visible, téléphone fixe.

```bash
python -m prototrip.selftest
python test_empty_video.py  # test d'intégration ; nécessite le modèle .task
python run.py data/input/squat.mp4
```

Ou séparément :

```bash
python -m prototrip.extract data/input/squat.mp4
python -m prototrip.analyze outputs/squat_landmarks.csv
```

Avec des mesures manuelles de référence :

Pour reproduire la comparaison préliminaire avec Kinovea, utiliser le fichier de référence et la vidéo locale correspondante :

```bash
python run.py data/input/votre_video_de_validation.mp4 --manual public_results/kinovea_reference.csv
```

Le fichier CSV doit contenir les colonnes suivantes :

- `bottom_frame` : numéro de l'image correspondant au point bas ;
- `knee_deg` : angle manuel du genou (obligatoire) ;
- `hip_deg` : angle manuel de la hanche (facultatif) ;
- `back_deg` : inclinaison manuelle du tronc (facultatif).

Les mesures Python et manuelles sont associées à partir du numéro d'image `bottom_frame`. Le fichier de référence fourni correspond uniquement à la vidéo utilisée pour cette validation ; il ne doit pas être réutilisé avec une autre vidéo.

## 5. Fichiers produits

- `*_skeleton.mp4` : vidéo avec squelette détecté.
- `*_landmarks.csv` : coordonnées normalisées des articulations par image.
- `*_angles.csv` : angles estimés à chaque image.
- `*_repetitions.csv` : résumé de chaque répétition détectée.
- `*_angles.png` : courbe de l'angle du genou au cours du temps.
- `*_summary.json` : statistiques et avertissements.
- `*_manual_comparison.csv` : comparaison avec les valeurs manuelles, si fournies.

## 6. Définitions des mesures

- **Angle du genou** : angle hanche–genou–cheville ; proche de 180° en extension.
- **Angle de hanche** : angle épaule–hanche–genou.
- **Inclinaison du dos** : inclinaison absolue du segment hanche–épaule par rapport à la verticale de l'image ; 0° signifie vertical.
- **Profondeur** : le prototype utilise l'angle minimal du genou au point bas comme indicateur. Ce n'est pas une profondeur anatomique en centimètres.

La détection des répétitions utilise des seuils heuristiques (115° au point bas, 155° au retour debout). Ce sont des paramètres techniques à calibrer sur les vidéos, pas des seuils universels de bonne exécution.

## 7. Protocole expérimental recommandé

1. Définir avant le test l'erreur angulaire maximale acceptable (par exemple une valeur choisie avec le coach, pas après observation des résultats).
2. Pour chaque répétition, figer l'image du point bas et mesurer le même angle avec un rapporteur numérique ou des points anatomiques clairement définis.
3. Garder la même convention de points pour l'outil et la référence manuelle.
4. Tester distance, hauteur du téléphone, éclairage et vêtements en ne changeant qu'un facteur à la fois.
5. Rapporter le nombre de poses détectées, le nombre de répétitions reconnues, l'erreur moyenne absolue (MAE), l'erreur maximale et les cas d'échec.
6. Faire relire les résultats par un coach ou un kinésithérapeute. Ne pas transformer les mesures en diagnostic ou prescription.

Pour une comparaison plus rigoureuse, mesure plusieurs images par répétition et plusieurs répétitions par personne. Distingue l'erreur de détection de pose, l'erreur de placement des points de référence et la variabilité entre prises.

## 8. Conditions de tournage

- Caméra fixe, objectif à hauteur approximative de hanche, vue strictement latérale.
- Corps entier visible, y compris les pieds ; éviter le grand-angle et le contre-jour.
- Sujet suffisamment éloigné pour éviter les déformations de perspective.
- Vêtements permettant de distinguer les contours corporels.
- Un seul sujet dans le cadre.
- Conserver les vidéos originales et noter les conditions de prise de vue.

## 9. Limites techniques à annoncer

- Une vue de profil ne permet pas d'évaluer correctement le valgus du genou (genou qui rentre vers l'intérieur).
- Les coordonnées normalisées sont des coordonnées d'image, pas des distances physiques.
- La caméra inclinée, le sujet tourné vers la caméra ou les articulations masquées dégradent les résultats.
- Le modèle peut confondre les côtés ou perdre des articulations.
- L'algorithme de répétitions est volontairement simple et peut manquer ou compter deux fois une répétition.
- La mesure 2D n'est pas équivalente à une analyse biomécanique 3D ou à l'évaluation d'un professionnel.

## 10. Arborescence

```text
prototrip27/
├── prototrip/
│   ├── __init__.py
│   ├── analyze.py
│   ├── extract.py
│   ├── geometry.py
│   ├── insights.py
│   ├── pose.py
│   ├── run.py
│   └── selftest.py
├── public_results/
│   ├── kinovea_reference.csv
│   └── kinovea_comparison.csv
├── .gitignore
├── README.md
├── app.py
├── export_frames.py
├── render_overlay.py
├── requirements.txt
├── run.py
└── test_empty_video.py
```

## Analyse temporelle, retours explicables, profil (nouveau)

`run.py` ajoute maintenant, pour chaque vidéo :

- dans `*_repetitions.csv` : `descent_s`, `ascent_s`, `rep_duration_s`, `tempo_ratio`, `bottom_hold_s` (durées entre les passages de seuil de la détection ; vides pour une répétition incomplète) ;
- dans `*_summary.json` : `temporal_analysis` (médianes, écarts-types, tendances sur la séance) et `feedback` ;
- `*_feedback.txt` : les mêmes retours en texte. Chaque phrase cite la mesure qui la justifie. `[i]` = information, `[!]` = écart notable, `[!!]` = mesure peu fiable.

Les écarts ne sont signalés que s'ils dépassent le bruit de mesure (`NOISE_FLOOR_DEG` dans `prototrip/insights.py`, estimé lors d'une validation préliminaire sur 1 participant : à réévaluer avec davantage de participants. Les tendances décrivent un changement observable, pas de la fatigue. Les répétitions marquées (visibilité faible, changement de côté, incomplète) sont écartées des statistiques.

Profil personnel :

```
python run.py data/input/squat.mp4 --profile participant_01
```

La première séance crée `profiles/participant_01.json` (référence) ; chaque séance ajoute une ligne à `profiles/participant_01_sessions.csv`. Les séances suivantes sont comparées à la référence ; `--reset-baseline` la remplace. La comparaison n'a de sens que si les vidéos sont filmées au même endroit, à la même distance et à la même hauteur.

## Interface (Streamlit)

```
pip install -r requirements.txt
streamlit run app.py
```
Ouvre une page locale (http://localhost:8501). Barre latérale : importer une vidéo et l'analyser (profil facultatif),
ou choisir une séance déjà analysée dans `outputs/`. Onglets : Séance (retours, relecture image par image, détail par
répétition), Courbes, Historique (par profil), Fiabilité et limites (comparaison Kinovea vs seuils fixés).
Les seuils lus sont ceux de `thresholds.json` s'il existe, sinon 5° genou / 8° hanche / 8° tronc / biais 3°.

## 11. Validation préliminaire avec Kinovea

Une première comparaison avec des mesures manuelles réalisées dans Kinovea a été effectuée sur un participant et six répétitions. Les seuils d'acceptation avaient été fixés avant l'analyse.

| Mesure | MAE observée | Seuil d'acceptation | Résultat |
|---|---:|---:|---|
| Tronc | 1,8° | ≤ 8° | Accepté |
| Genou | 8,3° | ≤ 5° | Non accepté |
| Hanche | 10,9° | ≤ 8° | Non accepté |

Pour le genou, le biais observé est de −8,3°, supérieur en valeur absolue à la limite fixée de 3°.

Ces résultats sont préliminaires et ne permettent pas de conclure à une validité générale de la méthode. La mesure du tronc respecte le critère défini, tandis que les mesures du genou et de la hanche nécessitent des investigations supplémentaires. Le nombre de participants doit être augmenté avant toute conclusion plus générale.
