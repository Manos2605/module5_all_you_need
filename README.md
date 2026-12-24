# AllYouNeed 237 - Module 5 : Recommandation & Prévision

Service de recommandation par session (« Vous aimerez aussi ») et de prévision de demande par catégorie, avec réseaux récurrents (GRU et LSTM sous PyTorch).

## Architecture

- `src/models.py` : classes PyTorch partagées (`SessionRNN`, `DemandLSTM`).
- `src/baselines.py` : baselines de référence et métriques (`HR@K`, `MRR@K`).
- `src/service.py` : fonctions simples du service réel (`health`, `recommend`, `forecast`, `load_models`).
- `src/mock_service.py` : fonctions simples de la doublure (mock).
- `src/api.py` / `src/mock_api.py` : enveloppes FastAPI (optionnelles).
- `notebooks/module5_models.ipynb` : entraînement, comparaison, visualisation, sauvegarde des poids.
- `data/products.json` : catalogue réel (1 762 produits) conservé pour l'entraînement.
- `src/collect_catalog.py` : récupère le catalogue du site en une seule requête.
- `docs/openapi_c6.yaml` : contrat C6.
- `tests/` : tests de la doublure et du vrai service.

## Modèles et paramètres

- Recommandation (`SessionRNN`) : embedding 32, hidden 64, GRU, sortie sur le vocabulaire des produits (1 762). Sessions de longueur max 6, padding à gauche.
- Prévision (`DemandLSTM`) : entrée 1, hidden 32, sortie 1. Fenêtre glissante de 5 semaines, divisée par sa moyenne pour marcher à toutes les échelles.
- Entraînement recommandation : 12 époques, batch 32, lr 0.005.
- Entraînement prévision : 80 époques, lr 0.01.
- Données : 3 000 sessions simulées (split 80/20) et 100 semaines de demande simulée par catégorie (test sur les 20 dernières).

## Résultats (données simulées)

| Recommandation | HR@10 | MRR@10 |
|---|---|---|
| Popularité | 0,040 | 0,015 |
| Même Catégorie | 0,347 | 0,107 |
| Dernier Vu | 0,890 | 0,744 |
| GRU (utilisé par le service) | 0,888 | 0,712 |
| LSTM | 0,885 | 0,717 |

| Prévision | MAE | sMAPE |
|---|---|---|
| Dernière valeur (naïve) | 5,84 | 8,11 % |
| Moyenne mobile (5 semaines) | 4,40 | 6,18 % |
| LSTM | 4,42 | 6,17 % |

Les réseaux récurrents ne battent pas la meilleure baseline simple. L'explication est dans le notebook.

## Installation et lancement

```bash
pip install -r requirements.txt

# Entraîner les modèles (génère les poids et les graphiques)
python -m nbconvert --to notebook --execute --inplace notebooks/module5_models.ipynb

# Tests
pytest

# Doublure
python src/mock_api.py

# Service réel
uvicorn src.api:app --host 0.0.0.0 --port 8005
```

## Docker

```bash
docker build -t ayn237-module5 .
docker run -p 8005:8005 ayn237-module5
```

Variables d'environnement : `PORT` (8005) et `MODEL_DIR` (`/app/models`). Pour les changer, copier `.env.example` en `.env` et ajouter `--env-file .env` à `docker run`.

Les poids `.pt` sont suivis par Git LFS : après un clone, lancer `git lfs install` puis `git lfs pull` avant de construire l'image.

## Utilisation directe (fonctions simples)

```python
import sys; sys.path.insert(0, "src")
from service import load_models, recommend, forecast
load_models(".")
print(recommend(["21", "23"], 3))
print(forecast("Plomberie", [10, 12, 11, 14, 15], 2))
```

## Champ `source` des réponses

- `session` : recommandation calculée à partir de la session du client.
- `popularite` : session vide ou produits inconnus, on propose les articles populaires.
- `lstm` : prévision du modèle.
- `mock` : réponse de la doublure.

## Limites des données simulées

- **Pas de vrais clients :** le site n'a pas d'historique d'achats. Les sessions et la demande sont simulées, seul le catalogue (`data/products.json`) est réel. Les résultats sont donc indicatifs.
- **Simulation favorable à « Dernier Vu » :** l'article suivant dépend seulement du dernier article vu. Les scores élevés ne disent rien sur de vrais clients.
- **Pas de saisonnalité affirmée :** rien ne la montre dans les données, donc on n'en ajoute pas.
- **Catégories déséquilibrées :** de 14 à 370 produits. Un bon score sur une petite catégorie est facile à obtenir.
- **Écart avec l'énoncé :** 1 596 produits au relevé du 24 novembre 2026, 1 762 dans notre collecte.

Quand de vraies sessions seront disponibles, il faudra réentraîner les modèles.
