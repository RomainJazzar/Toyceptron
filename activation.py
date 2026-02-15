"""
Fonctions d'activation pour le réseau de neurones

Une fonction d'activation transforme la sortie brute d'un neurone
Elle ajoute de la non-linéarité au réseau
"""

def act_identity(x):
    """
    Fonction identité: ne change rien
    
    Utilisation: couche de sortie en régression
    
    Exemple:
        act_identity(5.2) -> 5.2
        act_identity(-3.1) -> -3.1
    """
    return x


def act_threshold(x):
    """
    Fonction seuil (step function)
    Retourne 1 si x > 0, sinon 0
    
    Utilisation: classification binaire simple (ancien temps)
    
    Exemple:
        act_threshold(0.5) -> 1
        act_threshold(-0.3) -> 0
        act_threshold(0) -> 0
    """
    if x > 0:
        return 1
    else:
        return 0


def act_relu(x):
    """
    ReLU (Rectified Linear Unit)
    Retourne x si x > 0, sinon 0
    
    Utilisation: la plus utilisée dans les réseaux modernes
    Avantage: calcul rapide, évite le "vanishing gradient"
    
    Exemple:
        act_relu(3.5) -> 3.5
        act_relu(-2.1) -> 0
        act_relu(0) -> 0
    """
    if x > 0:
        return x
    else:
        return 0