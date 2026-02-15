# Toyceptron - Réseau de Neurones from Scratch

##  Description

Toyceptron est un perceptron multi-couches (réseau de neurones) écrit en **Python pur** sans bibliothèques externes. L'objectif est de comprendre le fonctionnement interne d'un réseau de neurones en le construisant soi-même.

> *"What I cannot create I do not understand"* - Richard Feynman

---

##  Objectifs du projet

- ✅ Comprendre la structure d'un réseau de neurones
- ✅ Implémenter un neurone, une couche, un réseau complet
- ✅ Faire une **forward pass** (propagation avant)
- ✅ Utiliser uniquement des listes Python (pas de numpy)
- ❌ Pas d'entraînement (pas de backpropagation)

---

##  Structure du projet
```
toyceptron/
│
├── neuron.py          # Classe Neuron (unité de calcul)
├── layer.py           # Classe Layer (couche de neurones)
├── network.py         # Classe Network (réseau complet)
├── activation.py      # Fonctions d'activation
├── main.py            # Fichier de test (fourni)
└── README.md          # Documentation
```

---

##  Installation et lancement

### Prérequis
- Python 3.6 ou supérieur
- **Aucune bibliothèque externe**

### Cloner le projet
```bash
git clone https://github.com/prenom-nom/toyceptron.git
cd toyceptron
```

### Lancer le programme
```bash
python main.py
```

---

##  Comment ça marche ?

### 1 Le Neurone (`neuron.py`)

Un neurone fait un calcul simple :
```
sortie = (entrée₁ × poids₁) + (entrée₂ × poids₂) + ... + biais
```

**Exemple d'utilisation :**
```python
from neuron import Neuron

# Créer un neurone
n = Neuron(weights=[0.2, -0.1, 0.4], bias=0.0)

# Calculer sa sortie
x = [1.0, 2.0, 4.0]
resultat = n.forward(x)
print(resultat)  # 1.6
```

**Le calcul en détail :**
```
(1.0 × 0.2) + (2.0 × -0.1) + (4.0 × 0.4) + 0.0
= 0.2 - 0.2 + 1.6 + 0.0
= 1.6
```

---

### 2️ La Couche (`layer.py`)

Une couche = plusieurs neurones en parallèle.

**Exemple d'utilisation :**
```python
from layer import Layer

# Créer une couche avec 2 neurones
layer = Layer(
    weights_list=[
        [0.2, -0.1, 0.4],   # Poids neurone 1
        [-0.4, 0.3, 0.1]    # Poids neurone 2
    ],
    biases_list=[0.0, 0.1]
)

# Calculer les sorties
x = [1.0, 2.0, 4.0]
sorties = layer.forward(x)
print(sorties)  # [1.6, 0.7]
```

**Schéma :**
```
     x = [1.0, 2.0, 4.0]
           ↓        ↓
      Neurone 1  Neurone 2
           ↓        ↓
         1.6       0.7
```

---

### 3️ Le Réseau (`network.py`)

Le réseau empile plusieurs couches. La sortie d'une couche devient l'entrée de la suivante.

**Exemple d'utilisation :**
```python
from network import Network
from math import exp

def act_sigmoid(x):
    return 1 / (1 + exp(-x))

# Créer un réseau
net = Network(input_size=3, activation=act_sigmoid)

# Ajouter une couche cachée (2 neurones)
net.add(
    weights=[[0.2, -0.1, 0.4], [-0.4, 0.3, 0.1]],
    biases=[0.0, 0.1]
)

# Ajouter une couche de sortie (2 neurones)
net.add(
    weights=[[0.3, -0.1], [-0.5, 0.4]],
    biases=[0.2, -0.1]
)

# Faire une prédiction
x = [1.0, 2.0, 4.0]
sortie = net.forward(x)
print(sortie)
```

**Schéma du flux de données :**
```
Entrée [1.0, 2.0, 4.0]
         ↓
   Couche 1 (calcul brut)
         ↓
   [1.6, 0.7]
         ↓
   Activation (sigmoid)
         ↓
   [0.832, 0.668]
         ↓
   Couche 2 (calcul brut)
         ↓
   [0.5, -0.2]
         ↓
   Activation (sigmoid)
         ↓
   [0.622, 0.450] ← Sortie finale
```

---

##  Fonctions d'activation

| Fonction | Formule | Graphe | Utilisation |
|----------|---------|--------|-------------|
| **Identité** | `f(x) = x` | Ligne droite | Régression |
| **Seuil** | `f(x) = 1 si x > 0 sinon 0` | Marche d'escalier | Classification binaire |
| **Sigmoïde** | `f(x) = 1 / (1 + e^(-x))` | Courbe en S | Probabilités (0 à 1) |
| **ReLU** | `f(x) = max(0, x)` | Coude à 0 | Couches cachées |

---

##  Sortie attendue

Quand vous lancez `python main.py`, vous devriez voir :
```
Input: [1.0, 2.0, 4.0]

--- Test Neuron ---
Neurone h1 (brut): 1.6
Neurone h2 (brut): 0.7
Neurone h1 (activé): 0.8320183851339245
Neurone h2 (activé): 0.6681877721681662

--- Test Layer ---
Couche (valeurs brutes): [1.6, 0.7]
Couche (valeurs activées): [0.8320183851339245, 0.6681877721681662]

--- Test Network ---
Sortie finale du réseau: [0.5457207975862838, 0.47815410411312166]
```

---

##  Dépannage

### Erreur : `ModuleNotFoundError: No module named 'activation'`
➡️ Vous avez oublié de créer le fichier `activation.py`

### Les résultats ne correspondent pas
➡️ Vérifiez :
- L'ordre des poids et biais
- Que vous appelez bien `.forward()` sur chaque élément
- Que l'activation est appliquée APRÈS le calcul de chaque couche

### Erreur : `IndexError: list index out of range`
➡️ Le nombre de poids ne correspond pas au nombre d'entrées

---

##  Compétences visées

- ✅ Python
- ✅ Programmation Orientée Objet (POO)
- ✅ Bases du Machine Learning
- ✅ Compréhension des réseaux de neurones

---

##  Ressources

- [Article Wikipedia - Perceptron](https://fr.wikipedia.org/wiki/Perceptron)
- [Vidéo 3Blue1Brown - Neural Networks](https://www.youtube.com/watch?v=aircAruvnKk)
- [TensorFlow Playground](https://playground.tensorflow.org/)

---

##  Bonus (optionnels)

- [ ] Méthode `summary()` pour afficher l'architecture
- [ ] Gestion d'erreurs (tailles incompatibles)
- [ ] Activations différentes par couche
- [ ] Implémenter AND et OR manuellement
- [ ] Montrer que XOR nécessite une couche cachée
- [ ] Sauvegarder/charger le réseau (sérialisation)
- [ ] Support de batch (liste de vecteurs)

---

##  Auteur

**[Ton Prénom Nom]**  
La Plateforme - Promotion [Année]

---

##  Licence

Projet éducatif - La Plateforme

---

**Note importante :** Ce projet utilise volontairement des listes Python plutôt que numpy. C'est moins performant mais plus pédagogique pour comprendre les mécanismes internes.