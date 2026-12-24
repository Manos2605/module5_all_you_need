# Note méthodologique : Limites des données simulées (Module 5)

## 1. Contexte
Le catalogue de référence (`buildforlong.com`) ne dispose pas encore d'historique de navigation ni de transactions réelles. Le catalogue réel (1 762 produits) est conservé dans `data/products.json`. Les sessions de recommandation sont simulées sur ces produits réels, et la série de demande est simulée. Les résultats sont donc indicatifs.

## 2. Limites principales identifiées
1. **Absence de comportement utilisateur réel :** Les transitions entre articles dans un simulateur suivent des règles statistiques artificielles, sans les hésitations, comparaisons de prix ou abandon de panier d'un vrai client (maçon, électricien, particulier).
2. **Saisonnalité non démontrée :** En l'absence de relevés réels sur plusieurs mois ou années (saison sèche vs saison des pluies au Cameroun, périodes de grands chantiers), **aucune saisonnalité n'est affirmée**. La série simulée contient seulement un niveau, une légère tendance et du bruit. Le LSTM y fait comme une moyenne mobile (MAE 4,42 contre 4,40).
3. **Déséquilibre des catégories :** Le catalogue réel compte 16 catégories, de 14 à 370 produits. Sur des sessions simulées, les petites catégories risquent soit d'être sur-représentées artificiellement, soit d'avoir trop peu d'exemples pour généraliser.

4. **Simulation favorable à la baseline :** Dans nos sessions, l'article suivant dépend seulement du dernier article vu. La baseline « Dernier Vu » est donc presque idéale, et le GRU ne peut pas vraiment la dépasser (Recall@5 de 0,875 contre 0,890). Ce score élevé ne dit rien sur de vrais clients.
5. **Écart avec le relevé du projet :** Le relevé du 24 novembre 2026 compte 1 596 produits, notre collecte en compte 1 762.

## 3. Protocole d'évaluation honnête
* Chaque modèle récurrent est systématiquement comparé à des **baselines simples** (Top-Popularité, Dernier article vu, Prévision naïve, Moyenne mobile).
* Dès que la plateforme sera en production et collectera de vrais journaux de navigation (via le Module 6), les poids devront être ré-entraînés sur les données réelles.
