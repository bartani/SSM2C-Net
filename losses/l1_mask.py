import torch

class L1_mask(): 
    def __init__(self, outside_weight=0.1):
        self.outside_weight = outside_weight
    
    def __call__(self, sct, ct, mask):
        abs_diff = torch.abs(sct - ct)
        weighted = abs_diff * (mask + self.outside_weight * (1 - mask))
        return weighted.mean()