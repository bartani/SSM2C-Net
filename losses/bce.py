import torch

class BCE(): 
    def __init__(self):
        self.calc = torch.nn.BCEWithLogitsLoss()
    
    def __call__(self, x, y):
        return self.calc(x, y)