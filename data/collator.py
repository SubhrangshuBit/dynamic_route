from collections import defaultdict
import torch
import torch.nn.functional as F

class ZeroShotImageCollator:
    def __init__(self):
        return
    
    def __call__(self, batch):
        inputs = defaultdict(list)
        for data in batch:
            inputs['images'].append(data[0])
            inputs['reports'].append(data[1])

        inputs['images'] = torch.cat(inputs['images'], 0)

        return inputs

class ImageTextContrastiveCollator:
    def __init__(self):
        return
    def __call__(self, batch):
        inputs = defaultdict(list)
        for data in batch:
            inputs['images'].append(data[0])
            inputs['reports'].append(data[1])

        inputs['images'] = torch.cat(inputs['images'], 0)

        return inputs