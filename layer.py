from neuron import Neuron

class Layer:
    """
    Une couche = collection de neurones qui travaillent en parallèle
    
    Tous les neurones d'une couche:
    - Reçoivent la MÊME entrée
    - Ont des poids différents
    - Produisent chacun UNE sortie
    
    Si on a 3 neurones dans la couche, on aura 3 sorties
    """
    
    def __init__(self, weights_list, biases_list):
        """
        Création d'une couche avec plusieurs neurones
        
        Arguments:
            weights_list: liste de listes (chaque ligne = poids d'un neurone)
            biases_list: liste de nombres (un biais par neurone)
        
        Exemple:
            # Créer une couche avec 2 neurones
            layer = Layer(
                weights_list=[
                    [0.2, -0.1, 0.4],  # Poids du neurone 1
                    [-0.4, 0.3, 0.1]   # Poids du neurone 2
                ],
                biases_list=[0.0, 0.1]  # Biais de chaque neurone
            )
            
            Cette couche a 2 neurones, chacun attend 3 entrées
        """
        self.neurons = []  # Liste vide pour stocker nos neurones
        
        # On crée un neurone pour chaque ligne de poids
        for i in range(len(weights_list)):
            # On récupère les poids et le biais du neurone i
            neuron_weights = weights_list[i]
            neuron_bias = biases_list[i]
            
            # On crée le neurone et on l'ajoute à notre liste
            neuron = Neuron(weights=neuron_weights, bias=neuron_bias)
            self.neurons.append(neuron)
    
    def forward(self, inputs):
        """
        Fait passer les données dans tous les neurones de la couche
        
        Arguments:
            inputs: liste de nombres (l'entrée commune à tous les neurones)
        
        Retourne:
            liste de nombres (une sortie par neurone)
        
        Exemple:
            inputs = [1.0, 2.0, 4.0]
            
            Si on a 2 neurones:
            - neurone 1 calcule sa sortie -> 1.6
            - neurone 2 calcule sa sortie -> 0.7
            
            On retourne [1.6, 0.7]
        """
        outputs = []  # Liste vide pour stocker les sorties
        
        # Chaque neurone calcule sa sortie avec la même entrée
        for neuron in self.neurons:
            output = neuron.forward(inputs)
            outputs.append(output)
        
        return outputs