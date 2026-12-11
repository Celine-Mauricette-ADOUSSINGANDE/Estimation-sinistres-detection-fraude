# Sinistres automobiles : estimation du coût et détection de fraude

Prototype d'aide à la décision pour les équipes de gestion des sinistres. Il estime l'ordre de grandeur du coût d'un dossier, propose une priorité de contrôle antifraude et explique ses résultats.

> **L'application ne décide pas.** Un score de fraude sert à trier les contrôles : ce n'est pas une preuve.

## Fonctionnalités

- Analyse d'un dossier : coût estimé, fourchette, niveau d'alerte et facteurs explicatifs (SHAP).
- Traitement par lot d'un fichier CSV.
- Tableau de bord : filtres par État, type et gravité, indicateurs et dossiers à contrôler.
- Page des performances et des limites.
- Export de la fiche dossier, des résultats et des alertes.

## Données

[Auto Insurance Claims Data](https://www.kaggle.com/datasets/buntyshah/auto-insurance-claims-data) (Kaggle) : 1 000 dossiers américains de début 2015, dont 247 fraudes déclarées.

Les notebooks la téléchargent avec `kagglehub`. 

## Structure du projet

```text
.
├── Analyse_exploratoire_sinistres.ipynb
├── Preparation_donnees_sinistres.ipynb
├── Modelisation_evaluation_sinistres.ipynb
├── app_sinistres.py          # application Streamlit
├── test_application.py       # tests de recette
├── .streamlit/config.toml    # thème de l'application
├── donnees_preparees/        # généré par le notebook de préparation
└── modeles/                  # généré par le notebook de modélisation
```


## Méthode

- Découpage 80 % / 20 %, validation croisée en 5 parties sur l'entraînement, graine 42.
- Variables sensibles exclues : sexe, âge, études, profession, lien familial, loisirs, code postal.
- Montants détaillés exclus du modèle de coût, car leur somme donne la cible.

| Modèle de coût (validation croisée) | Erreur absolue moyenne |
| --- | --- |
| **Forêt aléatoire** (retenue) | 10 948 $ |
| Gradient boosting | 11 023 $ |
| Ridge | 11 739 $ |
| Référence : médiane par type de sinistre | 10 859 $ |

| Modèle de fraude (validation croisée) | PR-AUC |
| --- | --- |
| **Régression logistique** (retenue) | 0,54 |
| Forêt aléatoire | 0,52 |
| Gradient boosting | 0,48 |
| Référence aléatoire | 0,25 |

## Résultats sur le jeu de test

| Mesure | Résultat | Objectif | Statut |
| --- | --- | --- | --- |
| Fraude : précision | 53 % | ≥ 50 % | Atteint de justesse |
| Fraude : rappel | 73,5 % | ≥ 70 % | Atteint |
| Coût : gain sur la médiane par type | 1,6 % | ≥ 10 % | **Non atteint** |

## Limites

- Le coût n'est qu'un ordre de grandeur : le modèle sépare surtout les petits et les gros dossiers.
- En validation croisée, la précision de la fraude est de 47 %, sous l'objectif.
- La détection dépend fortement de la gravité du sinistre.
- Le score de fraude n'est pas calibré.
- Données petites, anciennes et américaines ; l'équité reste à auditer.
- Usage réel exclu sans réentraînement sur des données locales et validation RGPD.


## Auteur

Céline ADOUSSINGANDE
