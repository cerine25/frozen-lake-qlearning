# FrozenLake — Q-Learning 🥶🎯

Projet de Reinforcement Learning réalisé dans le cadre d'une formation en Data Science.
Un agent apprend, par **Q-learning**, à traverser un lac gelé (environnement `FrozenLake-v1` de [Gymnasium](https://gymnasium.farama.org/)) sans tomber dans les trous, afin d'atteindre le cadeau (objectif final).

## 📁 Structure du projet

| Fichier | Description |
|---|---|
| `frozen_lake_qlearning.py` | Entraîne l'agent par Q-learning, évalue ses performances et sauvegarde une courbe d'apprentissage (récompense moyenne par épisode). |
| `frozen_lake_demo.py` | Entraîne l'agent puis ouvre une fenêtre graphique (pygame) pour **visualiser** l'agent jouer une partie en temps réel. Relance automatiquement une partie si l'agent perd, jusqu'à obtenir une victoire. |

## ⚙️ Algorithme

- **Méthode** : Q-learning (apprentissage par renforcement tabulaire, off-policy)
- **Environnement** : `FrozenLake-v1`, grille 4x4, `is_slippery=True` (sol glissant → environnement stochastique)
- **Stratégie d'exploration** : epsilon-greedy avec décroissance exponentielle
- **Mise à jour de la Q-table** :

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

| Paramètre | Valeur |
|---|---|
| Épisodes d'entraînement | 5000 |
| Taux d'apprentissage (α) | 0.8 |
| Facteur de discount (γ) | 0.95 |
| Epsilon initial | 1.0 |
| Epsilon minimum | 0.01 |

> ℹ️ Avec `is_slippery=True`, même un agent bien entraîné ne gagne pas 100 % du temps : le sol glissant introduit de l'aléatoire dans les déplacements. Un taux de victoire d'environ 70-75 % est normal et attendu sur cette carte.

## 🚀 Installation

Nécessite Python 3.10+ (testé avec Python 3.11).

```bash
pip install gymnasium numpy matplotlib pygame
```

## ▶️ Utilisation

**Entraînement + courbe d'apprentissage :**
```bash
python frozen_lake_qlearning.py
```

**Démo visuelle (fenêtre pygame agrandie) :**
```bash
python frozen_lake_demo.py
```

## 🖼️ Aperçu

*(Ajoute ici une capture d'écran de la fenêtre de démo ou de la courbe d'apprentissage, par exemple `![demo](demo.png)`)*

## 👤 Auteur

Cerine — Formation Data Science
