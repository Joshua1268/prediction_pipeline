# Prévision de la demande en fruits et légumes

Application Streamlit pour prévoir les ventes de produits périssables et en déduire les réassorts et les prix. Les données sont synthétiques : `generate_synthetic_data.py` produit deux ans de ventes, de stocks et de clients avec des effets de saison.

Le modèle (`prediction_model.py`) est une forêt aléatoire, ou une régression linéaire pour comparer, qui prédit la quantité vendue par produit et par jour à partir du produit et de sa catégorie, du calendrier (jour, mois, saison, week-end), du prix et de la durée de conservation. Ses prévisions servent ensuite à trois choses :

- la demande sur les 30 prochains jours pour un produit ;
- le point de réassort et la quantité à commander, en tenant compte de la durée de conservation ;
- un prix suggéré pour les 7 prochains jours selon la demande prévue.

L'application les présente dans cinq écrans : vue d'ensemble, exploration des données, prévisions, stocks et prix.

## Lancer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Si les fichiers de `data/` manquent, l'application les génère au lancement. Pour les refaire : `python generate_synthetic_data.py`.
