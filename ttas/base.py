import torch
import torch.nn as nn

from data.imagenet_prompts import imagenet_classes
from data.datautils import prepare_imagenet_classnames, prepare_medimeta_classnames, ID_to_DIRNAME


class BaseTTAModule(nn.Module):

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.name = "BaseTTAModule"
        self.seed = kwargs.get("seed", "0")
    
    def prepare_optimizer(self):
        raise NotImplementedError
    
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    def __str__(self) -> str:
        return self.name
    
    @property
    def trainable_params(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def prepare_for_training(self, set_id, dataset):
        # imagenet variants
        if set_id in ['A', 'R', 'K', 'V', 'I']:
            classnames = prepare_imagenet_classnames(set_id, imagenet_classes)
        # medimeta variants
        elif ID_to_DIRNAME[set_id] == 'medimeta':
            classnames = prepare_medimeta_classnames(set_id, dataset)
        elif len(set_id) > 1: 
            classnames = eval("{}_classes".format(set_id.lower()))
        
        classnames = [name.replace("-", "") for name in classnames]
        # pre-compute the text embeddings for all CLIPs around
        if hasattr(self.model, "reset_classnames"):
            self.model.reset_classnames(classnames)

        self.classnames = classnames
        if ID_to_DIRNAME[set_id] == 'medimeta':
            # Count images per class
            class_counts = {cls: 0 for cls in list(dataset.classes.values())}
            for _, label in dataset:
                class_counts[dataset.classes[label.item()]] += 1
            self.balanced_weights = torch.tensor(list(class_counts.values()))/dataset.info["splits_num_samples"][dataset.split]


def confidence_filter(logits: torch.Tensor, probs: torch.Tensor, top:float, return_idx: bool=False):
    batch_entropy = -(probs * probs.log()).sum(1)
    full_idx = torch.argsort(batch_entropy, descending=False)
    filt_idx = full_idx[:int(batch_entropy.size()[0] * top)]
    if not return_idx:
        return logits[filt_idx]
    return logits[filt_idx], filt_idx, full_idx