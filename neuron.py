class Neuron:
    """
    Un neurone = une petite calculatrice qui fait :
    - Je multiplie chaque entrée par son poids
    - J'additionne tout ça
    - J'ajoute le biais
    
    C'est l'unité de base du réseau de neurones
    """
    
    def __init__(self, weights, bias):
        """
        Création d'un neurone avec ses paramètres
        
        Arguments:
            weights: liste de nombres (un poids par entrée attendue)
            bias: un nombre (le décalage qu'on ajoute au résultat)
        
        Exemple:
            n = Neuron(weights=[0.5, -0.3, 0.2], bias=0.1)
        """
        self.weights = weights  # On stocke les poids
        self.bias = bias        # On stocke le biais
    
    def forward(self, inputs):
        """
        Calcule la sortie du neurone pour une entrée donnée
        
        Formule: sortie = (input[0] * weight[0]) + (input[1] * weight[1]) + ... + bias
        
        Arguments:
            inputs: liste de nombres (les valeurs d'entrée)
        
        Retourne:
            un nombre (le résultat du calcul)
        
        Exemple:
            inputs = [1.0, 2.0, 4.0]
            weights = [0.2, -0.1, 0.4]
            bias = 0.0
            
            Calcul: (1.0 * 0.2) + (2.0 * -0.1) + (4.0 * 0.4) + 0.0
                  = 0.2 - 0.2 + 1.6 + 0.0
                  = 1.6
        """
        # On commence avec 0
        total = 0
        
        # On multiplie chaque entrée par son poids et on additionne
        for i in range(len(inputs)):
            total += inputs[i] * self.weights[i]
        
        # On ajoute le biais à la fin
        total += self.bias
        
        return total