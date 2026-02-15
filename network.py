from layer import Layer

class Network:
    """
    Le réseau = empiler plusieurs couches les unes après les autres
    
    Le voyage des données:
    Entrée -> Couche 1 -> Activation -> Couche 2 -> Activation -> ... -> Sortie
    
    La sortie d'une couche devient l'entrée de la suivante
    """
    
    def __init__(self, input_size, activation):
        """
        Initialise un réseau vide (sans couches)
        
        Arguments:
            input_size: nombre de valeurs en entrée du réseau
            activation: fonction à appliquer après chaque couche
        
        Exemple:
            net = Network(input_size=3, activation=act_sigmoid)
            # Créé un réseau qui attend 3 valeurs en entrée
            # et qui utilisera sigmoid comme activation
        """
        self.input_size = input_size      # On mémorise la taille d'entrée
        self.activation = activation      # On garde la fonction d'activation
        self.layers = []                  # Liste vide de couches (au début)
    
    def add(self, weights, biases):
        """
        Ajoute une nouvelle couche au réseau
        
        Arguments:
            weights: liste de listes (poids de tous les neurones)
            biases: liste de nombres (biais de tous les neurones)
        
        Exemple:
            # Ajouter une couche de 2 neurones
            net.add(
                weights=[[0.2, -0.1, 0.4], [-0.4, 0.3, 0.1]],
                biases=[0.0, 0.1]
            )
        """
        # On crée une nouvelle couche
        new_layer = Layer(weights_list=weights, biases_list=biases)
        
        # On l'ajoute à la fin de notre liste de couches
        self.layers.append(new_layer)
    
    def forward(self, inputs):
        """
        Fait passer les données à travers TOUT le réseau
        
        Arguments:
            inputs: liste de nombres (l'entrée initiale)
        
        Retourne:
            liste de nombres (la sortie finale du réseau)
        
        Déroulement:
            1. On part avec inputs = [1.0, 2.0, 4.0]
            2. Couche 1 calcule -> [1.6, 0.7] (brut)
            3. On applique activation -> [0.83, 0.67] (activé)
            4. Ces valeurs activées entrent dans Couche 2
            5. Couche 2 calcule -> [0.5, -0.2, 0.3] (brut)
            6. On applique activation -> [0.62, 0.45, 0.57] (activé)
            7. Et ainsi de suite...
        """
        # On commence avec l'entrée du réseau
        current_data = inputs
        
        # On fait passer les données dans chaque couche
        for layer in self.layers:
            # Étape 1: La couche calcule ses sorties brutes
            raw_outputs = layer.forward(current_data)
            
            # Étape 2: On applique l'activation sur chaque sortie
            activated_outputs = []
            for value in raw_outputs:
                activated_value = self.activation(value)
                activated_outputs.append(activated_value)
            
            # La sortie activée devient l'entrée de la couche suivante
            current_data = activated_outputs
        
        # À la fin, current_data contient la sortie finale du réseau
        return current_data