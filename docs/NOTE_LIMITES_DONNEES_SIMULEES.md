# Note méthodologique : Limites des données simulées (Module 5)

## 1. Contexte
Le catalogue de référence (`buildforlong.com`) ne dispose pas encore d'historique de navigation ni de transactions réelles. Le catalogue réel (1 762 produits) est conservé dans `data/products.json`. Les sessions de recommandation sont simulées sur ces produits réels, et la série de demande est simulée. Les résultats sont donc indicatifs.

## 2. Limites principales identifiées
1. **Absence de comportement utilisateur réel :** Les transitions entre articles dans un simulateur suivent des règles statistiques artificielles, sans les hésitations, comparaisons de prix ou abandon de panier d'un vrai client (maçon, électricien, particulier).
2. **Saisonnalité non démontrée :** En l'absence de relevés réels sur plusieurs mois ou années (saison sèche vs saison des pluies au Cameroun, périodes de grands chantiers), **aucune saisonnalité n'est affirmée**. Le modèle LSTM de prévision capture uniquement une tendance locale et du bruit.
3. **Déséquilibre des catégories :** Le catalogue réel compte 16 catégories, de 13 à 370 produits environ. Sur des sessions simulées, les petites catégories risquent soit d'être sur-représentées artificiellement, soit d'avoir trop peu d'exemples pour généraliser.

## 3. Protocole d'évaluation honnête
* Chaque modèle récurrent est systématiquement comparé à des **baselines simples** (Top-Popularité, Dernier article vu, Prévision naïve).
* Dès que la plateforme sera en production et collectera de vrais journaux de navigation (via le Module 6), les poids devront être ré-entraînés sur les données réelles.
