# Classifieur de Sentiment Multi-source (E-commerce Customer Voice)

Prédit le sentiment (positif, négatif ou neutre) d'un avis client reçu en **texte**, **image** (OCR) ou **audio** (transcription), via une API REST FastAPI et une mini-application web de test.

## 1. Installation des dépendances

1. Créer et activer un environnement virtuel :
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   (Linux / macOS : `source .venv/bin/activate`)

2. Installer les dépendances Python listées dans `requirements.txt` :
   ```bash
   pip install -r requirements.txt
   ```

3. Installer deux programmes externes (hors `pip`) :
   - **Tesseract OCR**, avec le pack de langue française (`fra`), utilisé par `pytesseract`.
   - **FFmpeg**, utilisé par Whisper pour lire les fichiers audio.

4. Entraîner le modèle (génère `models/model.pkl` et `models/vectorizer.pkl`) :
   ```bash
   python entrainement.py
   ```

## 2. Lancement de l'API et de la mini-application web

**Lancer l'API :**
```bash
uvicorn main:app --reload
```

**Mini-application web de test** (HTML/JS, servie par l'API, aucune commande supplémentaire) : ouvrir http://127.0.0.1:8000/ dans le navigateur.

**Documentation interactive Swagger** : http://127.0.0.1:8000/docs (ReDoc : http://127.0.0.1:8000/redoc).

**Lancer les tests automatisés :**
```bash
pytest -v
```

## 3. Captures d'écran

### Application web en fonctionnement
![Application web](docs/)

### Documentation interactive Swagger
![Swagger](docs/)
## Choix techniques
 
- **TF-IDF + Régression Logistique** : méthode simple, rapide, interprétable, adaptée à un petit dataset ; `class_weight="balanced"` pour équilibrer les classes ; `predict_proba` fournit l'indice de confiance.
- **Nettoyage minimal partagé** (`nettoyage.py`) : minuscules, accents et ponctuation retirés, stop-words filtrés. Les négations (`ne`, `pas`) et les mots d'intensité (`très`) sont conservés car ils portent le sentiment. Le même code sert à l'entraînement et à l'API, pour éviter tout décalage.
- **Architecture en cascade** : image et audio sont convertis en texte, puis un seul classifieur décide.
- **Interface HTML/JS statique** servie par FastAPI : aucun framework supplémentaire.
- **Tests** : unitaires (nettoyage, schémas) et d'intégration (4 endpoints, réponses 200 et 422). L'OCR et la transcription y sont simulés (`monkeypatch`) pour que les tests soient rapides et indépendants de Tesseract et Whisper.
## Limites

- **Taille et couverture du dataset** : Le modèle est entraîné sur **120 avis clients en français** (40 par classe). Bien que les performances se soient nettement améliorées (F1-macro en validation croisée : **0.735**, accuracy sur le jeu de test : **0.77**, voir [`models/metriques.json`](models/metriques.json)), des expressions très spécifiques, ironiques ou éloignées du vocabulaire e-commerce peuvent encore être mal classées.
- **Langue** : Le classifieur est conçu uniquement pour des avis en **français** ; les textes dans d'autres langues (ex. anglais) ne sont pas pris en charge.
- **Pistes d'amélioration** : Continuer d'enrichir le jeu de données avec des avis réels, tester des modèles de type SVM (`LinearSVC`) ou des embeddings pré-entraînés (ex. CamemBERT / SentenceTransformers).
