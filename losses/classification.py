import torch

class Classification(): 
    def __init__(self):
        self.calc = torch.nn.CrossEntropyLoss()
    
    def __call__(self, c_mri, c_ct):
        labels_mri = torch.zeros_like(c_mri)
        labels_ct = torch.ones_like(c_ct)
        return (self.calc(c_mri, labels_mri) + self.calc(c_ct, labels_ct))/2