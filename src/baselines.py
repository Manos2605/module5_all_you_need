from collections import Counter
import numpy as np

class PopularityBaseline:
    """Recommande simplement les articles les plus vus dans le jeu d'entraînement."""
    def __init__(self):
        self.top_items = []

    def fit(self, sessions):
        counts = Counter()
        for sess in sessions:
            counts.update(sess)
        self.top_items = [item for item, _ in counts.most_common()]

    def predict(self, session, top_k=5):
        recs = [item for item in self.top_items if item not in session]
        return recs[:top_k]

class LastItemBaseline:
    """Recommande les articles qui suivent le plus souvent le dernier article vu (Markov ordre 1)."""
    def __init__(self):
        self.transitions = {}

    def fit(self, sessions):
        counts = {}
        for sess in sessions:
            for i in range(len(sess) - 1):
                curr_item, next_item = sess[i], sess[i + 1]
                counts.setdefault(curr_item, Counter())[next_item] += 1
        for k, counter in counts.items():
            self.transitions[k] = [item for item, _ in counter.most_common()]

    def predict(self, session, top_k=5):
        if not session:
            return []
        last = session[-1]
        candidates = self.transitions.get(last, [])
        return [item for item in candidates if item not in session][:top_k]

class CategoryBaseline:
    """Recommande les articles les plus vus dans la catégorie du dernier article."""
    def __init__(self, cat_of):
        self.cat_of = cat_of
        self.top_by_cat = {}

    def fit(self, sessions):
        counts = Counter()
        for sess in sessions:
            counts.update(sess)
        for item, _ in counts.most_common():
            self.top_by_cat.setdefault(self.cat_of[item], []).append(item)

    def predict(self, session, top_k=5):
        if not session:
            return []
        candidates = self.top_by_cat.get(self.cat_of.get(session[-1]), [])
        return [item for item in candidates if item not in session][:top_k]

def evaluate_predictions(test_sessions, model_predict_fn, top_k=5):
    """Calcule HR@K et MRR@K sur le dernier élément de chaque session de test."""
    hits = []
    mrrs = []
    for sess in test_sessions:
        if len(sess) < 2:
            continue
        context, target = sess[:-1], sess[-1]
        preds = model_predict_fn(context, top_k=top_k)
        if target in preds:
            hits.append(1.0)
            rank = preds.index(target) + 1
            mrrs.append(1.0 / rank)
        else:
            hits.append(0.0)
            mrrs.append(0.0)
    return {
        f"HR@{top_k}": round(float(np.mean(hits)), 4),
        f"MRR@{top_k}": round(float(np.mean(mrrs)), 4)
    }
