# AllYouNeed 237 - Module 5 : Recommandation & Prévision

Service de recommandation par session (« Vous aimerez aussi ») et de prévision de demande par catégorie, avec réseaux récurrents (GRU et LSTM sous PyTorch).

## Architecture

- `src/models.py` : classes PyTorch partagées (`SessionRNN`, `DemandLSTM`).
- `src/baselines.py` : baselines de référence et métriques (`Recall@K`, `MRR@K`).
- `src/service.py` : fonctions simples du service réel (`health`, `recommend`, `forecast`, `load_models`).
- `src/mock_service.py` : fonctions simples de la doublure (mock).
- `src/api.py` / `src/mock_api.py` : enveloppes FastAPI (optionnelles).
- `notebooks/module5_models.ipynb` : entraînement, comparaison, visualisation, sauvegarde des poids.
- `data/products.json` : catalogue réel (1 762 produits) conservé pour l'entraînement.
- `tests/` : tests de contrat et de fumée.

## Modèles et paramètres

- Recommandation (`SessionRNN`) : embedding 32, hidden 64, GRU, sortie sur le vocabulaire des produits (1 762). Sessions de longueur max 6, padding à gauche.
- Prévision (`DemandLSTM`) : entrée 1, hidden 32, sortie 1. Fenêtre glissante de 5 semaines.
- Entraînement recommandation : 12 époques, batch 32, lr 0.005.
- Entraînement prévision : 80 époques, lr 0.01.
- Données : 600 sessions simulées par catégorie, split 80/20.

## Installation et lancement

```bash
pip install -r requirements.txt

# Entraîner les modèles (génère les poids et les graphiques)
python -m nbconvert --to notebook --execute notebooks/module5_models.ipynb

# Tests
pytest

# Doublure
python src/mock_api.py

# Service réel
uvicorn src.api:app --host 0.0.0.0 --port 8005
```

## Utilisation directe (fonctions simples)

```python
import sys; sys.path.insert(0, "src")
from service import load_models, recommend, forecast
load_models(".")
print(recommend(["21", "23"], 3))
print(forecast("Plomberie", [10, 12, 11, 14, 15], 2))
```

## Limites

Les sessions et la série de demande sont simulées ; voir `docs/NOTE_LIMITES_DONNEES_SIMULEES.md`. Le catalogue réel est conservé dans `data/products.json`. Pas de Docker : transmission simplifiée.