from collections import defaultdict, OrderedDict
from copy import deepcopy
import os
import math
from icecream import ic
import pdb
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
from copy import deepcopy
from sklearn.model_selection import train_test_split
from torch.cuda.amp import autocast, GradScaler
from torch.nn import CrossEntropyLoss
from inspect import getmembers, isfunction
import torch.nn.functional as F
import clip
import torch
import scipy
import random
import string
from transformers import AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, PeftModel

CONCEPT_TASKS  = list(string.ascii_uppercase)


##########################################################################################################################
######################################################### CLASSES ########################################################
##########################################################################################################################

def recursively_setattr(model, key, new_module):
    """Recursively set an attribute from the model. Supports layer sequences < 20 layers deep."""
    stages = key.split('.')
    x = getattr(model, stages[0])
    for stage in stages[1:-1]:
        if stage in [str(i) for i in range(20)]:
            x = x[int(stage)]
            continue
        x = getattr(x, stage)
    setattr(x, stages[-1], new_module)
    
    
def recursively_getattr(model, key):
    """Recursively get an attribute from the model. Supports layer sequences < 20 layers deep."""
    stages = key.split('.')
    x = model
    for stage in stages:
        if stage in [str(i) for i in range(20)]:
            x = x[int(stage)]
            continue
        x = getattr(x, stage)
    return x


class LoRAABLayer(nn.Module):
    """Combine LoRA AB parameters in a Huggigface ViT layer."""
    def __init__(self, linear):
        super().__init__()
        self.linear_weight = linear.weight
        self.linear_bias = linear.bias
        self.AB_weight = nn.Parameter(linear.lora_B.default.weight.data @ linear.lora_A.default.weight.data)
        
    def forward(self, x):
        linear_out = F.linear(x, self.linear_weight, self.linear_bias)
        lora_out = F.linear(x, self.AB_weight)
        return linear_out + lora_out
    
class LinearLayer(nn.Module):
    """Combine LoRA AB parameters in a Huggigface ViT layer and inject them into the original weights."""
    def __init__(self, linear):
        super().__init__()
        AB = linear.lora_B.default.weight.data @ linear.lora_A.default.weight.data
        self.linear_weight = nn.Parameter(linear.weight.data + AB)
        self.linear_bias = linear.bias
        
    def forward(self, x):
        linear_out = F.linear(x, self.linear_weight, self.linear_bias)
        return linear_out


def combine_lora_layers(model):
    """Combine LoRA AB layers in a Hugging Face ViT model."""
    for i in tqdm(range(len(model.vision_model.base_model.model.encoder.layers))):
        header = f'vision_model.base_model.model.encoder.layers.{i}'
        # Query module
        query_module = recursively_getattr(model, f'{header}.self_attn.q_proj')
        recursively_setattr(
            model, f'{header}.self_attn.q_proj',
            LinearLayer(query_module)
        )
        # Key module
        key_module = recursively_getattr(model, f'{header}.self_attn.k_proj')
        recursively_setattr(
            model, f'{header}.self_attn.k_proj',
            LinearLayer(key_module)
        )
        # Value module
        value_module = recursively_getattr(model, f'{header}.self_attn.v_proj')
        recursively_setattr(
            model, f'{header}.self_attn.v_proj',
            LinearLayer(value_module)
        )
        # Output module
        output_module = recursively_getattr(model, f'{header}.self_attn.out_proj')
        recursively_setattr(
            model, f'{header}.self_attn.out_proj',
            LinearLayer(output_module)
        )
    return model
    

class SpoofModel(torch.nn.Module):
    """wrap model, allow for multiple forward passes at once."""
    def __init__(self, models):
        super().__init__()
        self.models = models
        
    def forward(self, x):
        """Call all models returning list of their outputs."""
        return [model(x) for model in self.models]
    
    def parameters(self):
        """Return list of parameters from first model."""
        return self.models[0].parameters()


class EarlyStopper:
    # Copied from: https://stackoverflow.com/questions/71998978/early-stopping-in-pytorch.
    def __init__(self, patience=1, min_delta=0, by_loss=False):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.max_validation_acc = -np.inf

    def early_stop(self, validation_acc):
        if validation_acc > self.max_validation_acc:
            self.max_validation_acc = validation_acc
            self.counter = 0
        elif validation_acc < (self.max_validation_acc - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def assign_learning_rate(param_group, new_lr):
    """Assign a new learning rate to a parameter group."""
    param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    """Warmup learning rate schedule."""
    return base_lr * (step + 1) / warmup_length


def cosine_lr(optimizer, base_lrs, warmup_length, steps):
    """Cosine learning rate schedule."""
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    assert len(base_lrs) == len(optimizer.param_groups)
    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = _warmup_lr(base_lr, warmup_length, step)
            else:
                e = step - warmup_length
                es = steps - warmup_length
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
            assign_learning_rate(param_group, lr)
    return _lr_adjuster

def step_lr(optimizer, base_lrs, start_lr, warmup_length, steps):
    """Step learning rate schedule."""
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    assert len(base_lrs) == len(optimizer.param_groups)
    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = start_lr
            else:
                e = step - warmup_length
                es = steps - warmup_length
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
            assign_learning_rate(param_group, lr)
    return _lr_adjuster

##########################################################################################################################
################################################## TRAIN/EVAL FUNCTIONS ##################################################
##########################################################################################################################

def evaluate_logits(model, loader, device, mask_class = None, eval = True):
    """Evaluate a model trained with standard CE on a dataset."""
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    for step, batch in enumerate(tqdm(loader)):
        batch.to(device)
        with torch.no_grad():
            outputs = model(**batch)
            if mask_class != None:
                if eval:
                    outputs.logits[:, mask_class] = -np.inf
                else:
                    outputs.logits[:, mask_class] = -1e10
            predictions = outputs.logits.argmax(dim=-1)
            total += batch["labels"].size(0)
            correct += (predictions == batch["labels"].to(device)).sum().item()
    return correct / total


# evaluates accuracy
def evaluate_cliphead(model, loader, class_vectors, remap_class_idxs=None, 
    return_confusion=False, task_info=None, return_loss=False, bin_task=False):
    """Evaluate a model with a cliphead on a dataset."""
    model.eval()
    correct = 0
    total = 0
    
    totals = np.array([0] * class_vectors.shape[0])
    corrects = np.array([0] * class_vectors.shape[0])

    device = get_device(model)
    losses = []
    loss_fn = CrossEntropyLoss()
    with torch.no_grad(), autocast():
        for inputs, labels in tqdm(loader, 'Evaluating CLIP head model'):
            encodings = model(inputs.to(device))
            normed_encodings = encodings / encodings.norm(dim=-1, keepdim=True)
            
            if task_info is not None:
                task_map = task_info['task_map']
                data_label_task = task_map[labels].to(device)
                task_features = torch.stack(task_info['task_features'], dim=0).transpose(-1, -2)[data_label_task]
                outputs = torch.einsum('ij,ijk->ik', normed_encodings, task_features)
                remap_class_idxs = task_info['remap_class_idxs']
            else:
                outputs = normed_encodings @ class_vectors.T
            pred = outputs.argmax(dim=1)
            if remap_class_idxs is not None:
                remapped_labels = remap_class_idxs[labels]
            else:
                remapped_labels = labels
            if bin_task:
                remapped_labels = F.one_hot(remapped_labels, num_classes=2).float().squeeze()
            
            loss = loss_fn(outputs, remapped_labels.to(device))
            losses += [loss.item()]

            for gt, p in zip(labels.to(device), pred):
                if remap_class_idxs is not None:
                    idx = gt
                    gt = remap_class_idxs[gt]
                else:
                    idx = gt
                
                is_correct = (gt == p).item()
                correct += is_correct
                
                if return_confusion:
                    totals[idx] += 1
                    corrects[idx] += is_correct
                    
            total += encodings.shape[0]
    
    overall_loss = np.mean(losses)

    if return_confusion:
        return correct / sum(totals), list(map(lambda a: a[0] / a[1], zip(corrects, totals))), overall_loss
    else:
        if return_loss:
            return correct / total, overall_loss
        return correct / total


def evaluate_cliphead_joint(
    model, loader, class_vectors, aux_class_map=None):
    """Evaluate a model with a cliphead in the Joint setting."""
    model.eval()
    
    topk_counts = {i: 0 for i in [1, 3, 5, 10]}
    
    total = 0
    device = 'cuda'
    model_confusions = np.zeros((class_vectors.shape[0], class_vectors.shape[0]))
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, 'Evaluating CLIP head model'):
            encodings = model(inputs.to(device))
            if isinstance(encodings, list):
                normed_encodings = torch.stack(
                    [encoding / encoding.norm(dim=-1, keepdim=True) for encoding in encodings], dim=0
                ) # [N, B, D]
                outputs = (normed_encodings.to(class_vectors.device) @ class_vectors.T) # [N, B, C]
                outputs = outputs.max(dim=0).values # [B]
            else:
                normed_encodings = encodings / encodings.norm(dim=-1, keepdim=True)
                outputs = (normed_encodings @ class_vectors.T) # [B, C]
            
            preds = outputs.argsort(dim=1, descending=True)
            # Map dataset class labels to new space
            if aux_class_map is not None:
                remapped_labels = aux_class_map[labels]
            else:
                remapped_labels = labels
            for gt, instance_preds in zip(remapped_labels, preds):
                gt_loc = torch.argwhere(instance_preds == gt).item()
                for k in topk_counts:
                    if gt_loc < k:
                        topk_counts[k] += 1
                model_confusions[gt, instance_preds[0]] += 1
            total += preds.shape[0]
            
    topk = {k: v / total for k, v in topk_counts.items()}
    
    return topk_counts, total, topk, model_confusions


def train_cliphead_lora(model, train_loader, test_loader, class_vectors, remap_class_idxs=None, eval_class_vectors=None, hyper_param_config=None):
    """Train a cliphead LoRA model."""
    epochs = hyper_param_config['epochs']
    optimizer = torch.optim.AdamW(model.parameters(), lr= hyper_param_config['lr'], weight_decay= hyper_param_config['wd'])
    ne_iters = len(train_loader)

    scheduler = cosine_lr(optimizer, hyper_param_config['lr'], hyper_param_config['warm_up'], epochs * ne_iters)

    scaler = GradScaler()
    loss_fn = CrossEntropyLoss(label_smoothing = hyper_param_config['label_smoothing'])

    device = get_device(model)
    
    losses = []
    acc = 0.
    pbar = tqdm(range(epochs), desc=f'finetuning, prev acc: {acc}: ')
    for epoch in pbar:
        model = model.train()
        for i, (inputs, labels) in tqdm(enumerate(train_loader), desc="iterating over epoch"):
            step = i + epoch * ne_iters
            optimizer.zero_grad(set_to_none=True)
            pdb.set_trace()
            # We assume input will be processed internally by model
            encodings = model(inputs.to(device))
            normed_encodings = encodings / encodings.norm(dim=-1, keepdim=True)
            logits = (100.0 * normed_encodings @ class_vectors.T)
            if remap_class_idxs is not None:
                remapped_labels = remap_class_idxs[labels].to(device)
            else:
                remapped_labels = labels.to(device)
            loss = loss_fn(logits, remapped_labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler(step)
            losses.append(loss.item())
            
        acc = evaluate_cliphead(model, test_loader, class_vectors=class_vectors, remap_class_idxs=remap_class_idxs)
        pbar.set_description(f'finetuning, prev acc: {acc}: ')
        print(f'Epoch {epoch}, Acc: {acc}')
    if eval_class_vectors is None:
        eval_class_vectors = class_vectors
    acc = evaluate_cliphead(model, test_loader, class_vectors=eval_class_vectors, remap_class_idxs=remap_class_idxs)
    return model, acc


##########################################################################################################################
############################################### EXPERIMENT CONFIG CREATION ###############################################
##########################################################################################################################

def prepare_data(config, device='cuda'):
    """ Load all dataloaders required for experiment. """
    if isinstance(config, list):
        return [prepare_data(c, device) for c in config]
    
    dataset_name = config['name']
    
    import dataset.configs as config_module
    data_config = deepcopy(getattr(config_module, dataset_name))
    data_config.update(config)
    data_config['device'] = device
    
    #NLI datasets
    if data_config['type'] == 'snli':
        from dataset.snli import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    
    elif data_config['type'] == 'mnli':
        from dataset.mnli import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    
    elif data_config['type'] == 'sick':
        from dataset.sick import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    
    elif data_config['type'] == 'qnli':
        from dataset.qnli import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    
    elif data_config['type'] == 'rte':
        from dataset.rte import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)

    elif data_config['type'] == 'scitail':
        from dataset.scitail import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)

    #-------------------------------------------------
    
    elif data_config['type'] == 'eurosat':
        from dataset.eurosat import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'stanford_cars':
        from dataset.cars import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'dtd':
        from dataset.dtd import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'mnist':
        from dataset.mnist import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'gtsrb':
        from dataset.gtsrb import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'svhn':
        from dataset.svhn import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'sun397':
        from dataset.sun397 import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'resisc45':
        from dataset.resisc45 import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    elif data_config['type'] == 'medimeta':
        from dataset.medimeta import prepare_train_loaders, prepare_test_loaders
        train_loaders = prepare_train_loaders(data_config)
        test_loaders = prepare_test_loaders(data_config)
    else:
        raise NotImplementedError(config['type'])
    
    try:
        return {
            'train': train_loaders,
            'test': test_loaders
        }
    except:
        pdb.set_trace()

        
def replace_sd_keys(sd, original, new):
    new_sd = {}
    for key, val in sd.items():
        new_key = key.replace(original, new)
        new_sd[new_key] =  val
    return new_sd


def prepare_param_handler(ft_config):
    """Load FT model parameter extractors"""
    if ft_config.get('type', None) == 'lora':
        from ft_handlers import LoRAHandler
        return LoRAHandler
    elif ft_config.get('type', None) == 'fft':
        from ft_handlers import FFTHandler
        return FFTHandler
    else:
        from ft_handlers import GeneralHandler
        return GeneralHandler
    

def check_sd_almost_equal(base, desired, okay_set=None):
    """Check if two state_dicts are almost equal."""
    for key in base.keys():
        if key not in desired:
            if okay_set is not None and key in okay_set:
                continue
            else:
                print(f"Key {key} not in desired")
                return False
    return True

def prepare_llama(config, device):
    """Load LLama models from config."""
    bases = []
    peft_config = LoraConfig(task_type=config["peft_config"]["task_type"],
                                inference_mode=config["peft_config"]["inference_mode"],
                                r=config["peft_config"]["r"],
                                lora_alpha=config["peft_config"]["lora_alpha"],
                                lora_dropout=config["peft_config"]["lora_dropout"],
                                target_modules = config["peft_config"]["target_modules"],
                                )
    model_name_or_path = config['name']
    ptm_model = AutoModelForSequenceClassification.from_pretrained(
                    model_name_or_path, return_dict=True, cache_dir=config['cachedir'], num_labels = 3)
    base_model = get_peft_model(ptm_model,peft_config)
    for idx, base_path in tqdm(enumerate(config['bases']), desc="Preparing Models", position=0, leave=True):
        if base_path.endswith('.pt'):
            base_model.load_state_dict(torch.load(base_path, map_location='cpu')) # Load fine-tuned model from local directory
        else: 
            base_model = PeftModel.from_pretrained(model = ptm_model, model_id = base_path) # Load model adapter from HF
        bases += [deepcopy(base_model)]
    # ptm_model_path = 'pretrained.pt' # load ptm_model from local directory
    # base_model.load_state_dict(torch.load(ptm_model_path, map_location='cpu'))
    ptm_model_path = 'hoffman-lab/KnOTS-Llama3_8B_lora_R16_pretrained_model'
    base_model = PeftModel.from_pretrained(model = ptm_model, model_id = ptm_model_path) # Load ptm_model from HF
    return {
        'bases': bases,
        'new': base_model
    }
    
def prepare_hf_clip(config, device):
    """Load Hugging Face (HF) ViT models from config."""
    bases = []
    from models.huggingface_clip import get_model_from_config
    for idx, base_path in tqdm(enumerate(config['bases']), desc="Preparing Models", position=0, leave=True):
        base_model = get_model_from_config(config, device)
        if base_path.endswith('.pt'):
            sd = torch.load(base_path, map_location=torch.device(device))
            # sd = replace_sd_keys(sd, 'lora_model', 'vision_model')
            # sd = replace_sd_keys(sd, 'linear_layer.', 'vision_head.')
            # sd = replace_sd_keys(sd, '.base_layer', '')
            if not check_sd_almost_equal(base_model.state_dict(), sd, okay_set={'vision_model.base_model.model.embeddings.position_ids'}):
                pdb.set_trace()
            base_model.load_state_dict(sd, strict=False)
        else: 
            base_model.vision_model = PeftModel.from_pretrained(model = base_model.vision_model.base_model.model, model_id = base_path)
            print(f"Loaded model from {base_path}")
        bases += [deepcopy(base_model)]
    new_model = get_model_from_config(config, device)
    
    return {
        'bases': bases,
        'new': new_model
    }

class ModelWrapper(torch.nn.Module):
    def __init__(self, model, feature_dim, num_classes, normalize=False, initial_weights=None):
        super(ModelWrapper, self).__init__()
        self.model = model
        self.classification_head = torch.nn.Linear(feature_dim, num_classes)
        self.normalize = normalize
        if initial_weights is None:
            initial_weights = torch.zeros_like(self.classification_head.weight)
            torch.nn.init.kaiming_uniform_(initial_weights, a=math.sqrt(5))
        self.classification_head.weight = torch.nn.Parameter(initial_weights.clone())
        self.classification_head.bias = torch.nn.Parameter(
            torch.zeros_like(self.classification_head.bias))

        # Note: modified. Get rid of the language part.
        if hasattr(self.model, 'transformer'):
            delattr(self.model, 'transformer')

    def forward(self, images, return_features=False):
        features = self.model.encode_image(images)
        if self.normalize:
            features = features / features.norm(dim=-1, keepdim=True)
        logits = self.classification_head(features)
        if return_features:
            return logits, features
        return logits


def get_model_from_sd(state_dict, base_model):
    feature_dim = state_dict['classification_head.weight'].shape[1]
    num_classes = state_dict['classification_head.weight'].shape[0]
    model = ModelWrapper(base_model, feature_dim, num_classes, normalize=True)
    for p in model.parameters():
        p.data = p.data.float()
    model.load_state_dict(state_dict)
    model = model.cuda()
    devices = [x for x in range(torch.cuda.device_count())]
    return torch.nn.DataParallel(model,  device_ids=devices)

def prepare_oc_vit(config, device):
    bases = []
    base_model, preprocess = clip.load(config['oc_name'], device, jit=False)
    NUM_MODELS = config['num_models']
    model_paths = [os.path.join(config['dir'], f'model_{i}.pt') for i in range(NUM_MODELS)]
    for j, model_path in enumerate(model_paths):
        print(f"loading model #{j}")
        assert os.path.exists(model_path)
        state_dict = torch.load(model_path, map_location=torch.device(device))
        model = get_model_from_sd(state_dict, base_model)
        bases += [model]
    pre_trained_state_dict = torch.load(config['pretrained_model_dir'], map_location=torch.device(device))
    new_model = get_model_from_sd(state_dict, base_model)
    print(f"All models have been loaded, we are ready to merge!")
    return {
        'bases' : bases,
        'new' : new_model
    }
    

def prepare_models(config, device='cuda'):
    """ Load all pretrained models in config. """
    if config['name'].startswith('oc_vit'):
        return prepare_oc_vit(config, device)    
    elif config['name'].startswith('hf_clip'):
        return prepare_hf_clip(config, device)
    elif config['name'].startswith('meta-llama'):
        return prepare_llama(config, device)
    else:
        raise NotImplementedError(config['name'])


def get_merging_fn(name):
    """Get the merging function from name tag."""
    import merging_functions
    vector_fns = dict([(k.replace('_merging', ''), v) for (k, v) in getmembers(merging_functions, isfunction) if '_merging' in k])
    return vector_fns[name]

    
def get_mask_fn(name):
    """Get the masking function from name tag."""
    import masking_ops
    masking_fns = dict([(k.replace('_masking', ''), v) for (k, v) in getmembers(masking_ops, isfunction) if '_masking' in k])
    return masking_fns[name]


def prepare_experiment_config(config):
    """ Load all functions/classes/models requested in config to experiment config dict. """
    models = prepare_models(config['model'], device=config['device'])

    if len(models['bases']) > 0 and hasattr(models['bases'][0], 'train_preprocess'):
        if isinstance(config['dataset'], list) and len(models['bases']) != len(config['dataset']):
            for dataset_config in config['dataset']:
                dataset_config['train_preprocess'] = models['bases'][0].train_preprocess
                dataset_config['eval_preprocess'] = models['bases'][0].val_preprocess

        elif isinstance(config['dataset'], list):
            for base, dataset_config in zip(models['bases'], config['dataset']):
                dataset_config['train_preprocess'] = base.train_preprocess
                dataset_config['eval_preprocess'] = base.val_preprocess
        else:
            config['dataset']['train_preprocess'] = models['bases'][0].train_preprocess
            config['dataset']['eval_preprocess'] = models['bases'][0].val_preprocess
    
    
    data = prepare_data(config['dataset'], device=config['device'])
    if config['eval_type'] == 'logits':
        if isinstance(data, list):
            dataset = data[-1]
        else:
            dataset = data
        
        if 'class_names' in dataset['test']:
            output_dim = len(dataset['test']['class_names'])
        else:
            output_dim = 1000
        
    else:
        output_dim = 512
        
    config['model']['output_dim'] = output_dim
    new_config = {
        'data': data,
        'models': models,
        'task_merge_config': config.get('task_merge_config', defaultdict()),
        'param_handler': prepare_param_handler(config['model'].get('ft_config', defaultdict()))
    }
    # Add outstanding elements
    for key in config:
        if key not in new_config:
            new_config[key] = config[key]
    return new_config


def get_config_from_name(name, device=None):
    """ Load config based on its name. """
    out = deepcopy(getattr(__import__('configs.' + name), name).config)
    if device is None and 'device' not in out:
        out['device'] = 'cuda'
    elif device is not None:
        out['device'] = device
    return out


##########################################################################################################################
#################################################### HELPER FUNCTIONS ####################################################
##########################################################################################################################

def set_seed(seed):
    """Set the seed for reproducibility."""
    print("Setting Seed to {}".format(seed))
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def write_to_csv(results, csv_file):
    """Write results to a csv file."""
    if not os.path.exists(csv_file):
        # Create dir if necessary
        os.makedirs(os.path.dirname(csv_file), exist_ok=True)
        keys = list(results.keys())
        # Remove '_' and Capitalize first letter of every word
        keys = [str(key).replace('_', ' ').title() for key in keys]
        names = ','.join(keys)
        with open(csv_file, 'a') as f:
            f.write(f"{names}\n")
    
    csv_line = ','.join([str(i) for i in results.values()])
    with open(csv_file, 'a') as f:
        f.write(f"{csv_line}\n")


def get_device(model):
    """Get the device of the model."""
    return next(iter(model.parameters())).device


def load_clip_features(class_names, device):
    """Create CLIP target labels for class names. Return a normalized tensor of shape (num_classes, 512)."""
    text_inputs = torch.cat([clip.tokenize(f"a photo of a {c}") for c in class_names]).to(device)
    model, preprocess = clip.load('ViT-B/32', device)
    with torch.no_grad():
        text_features = model.encode_text(text_inputs)

    text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features


def create_heldout_split(dataset, fraction): # root=dataset.root_og for most datasets
    root = dataset.root
    if hasattr(dataset, 'dataset'):
        val_set, test_set = train_test_split(dataset.dataset, test_size=fraction)
    else:
        val_set, test_set = train_test_split(dataset, test_size=fraction)
    val_set = dataset.__class__(root, train=dataset.train, transform=dataset.transform, base_set=val_set)
    test_set = dataset.__class__(root, train=dataset.train, transform=dataset.transform, base_set=test_set)
    return val_set, test_set
    

def save_model(model, save_path):
    torch.save(model.state_dict(), save_path)


def load_model(model, save_path, model_device='cuda'):
    sd = torch.load(save_path, map_location=torch.device(model_device))
    model.load_state_dict(sd)
    return model


def mean_confidence_interval(data, confidence=0.95):
    """Get confidence interval of data"""
    # copied from: https://stackoverflow.com/questions/15033511/compute-a-confidence-interval-from-sample-data
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t.ppf((1 + confidence) / 2., n-1) /1.96
    return tuple(np.array([m, h]).round(5).tolist())


def get_clip_encodings(path):
    return torch.load(path)


def vector_to_state_dict(vector, state_dict, remove_keys=[]):
    # create a reference dict to define the order of the vector
    reference_dict = deepcopy(state_dict)
    for key in remove_keys:
        if key in reference_dict:
            del reference_dict[key]
    sorted_reference_dict = OrderedDict(sorted(reference_dict.items()))
    # create a shared state dict using the refence dict
    torch.nn.utils.vector_to_parameters(vector, sorted_reference_dict.values())
    # add back the encoder and decoder embedding weights.
    if "transformer.shared.weight" in sorted_reference_dict:
        for key in remove_keys:
            sorted_reference_dict[key] = sorted_reference_dict[
                "transformer.shared.weight"
            ]
    return sorted_reference_dict

# ------------------------------------------------------------ #
# --------------------- Utility functions -------------------- #
# ------------------------------------------------------------ #
def extract_token(x, token_mode='cls'):
        """Extract token from input based on token_mode.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_dim) or (seq_len, batch_size, hidden_dim)
            token_mode: Mode to extract token from input. Can be 'cls' or 'mean'.
            
        Returns:
            token: Token tensor of shape (batch_size, hidden_dim) or (hidden_dim)
        """
        # Handle different input shapes
        # x is: (batch_size, seq_len, hidden_dim) or (seq_len, batch_size, hidden_dim)
        if len(x.shape) == 3:
            # Determine if it's (seq_len, batch_size, hidden_dim) or (batch_size, seq_len, hidden_dim)
            if x.shape[0] < x.shape[1] and x.shape[0] > 1:
                # Likely (seq_len, batch_size, hidden_dim) - transpose to (batch_size, seq_len, hidden_dim)
                x = x.permute(1, 0, 2)
            
            if token_mode == 'cls':
                # Use first token (CLS token)
                token = x[:, 0, :]  # (batch_size, hidden_dim)
            elif token_mode == 'mean':
                # Use mean of non-CLS tokens (tokens 1:)
                if x.shape[1] > 1:
                    token = x[:, 1:, :].mean(dim=1)  # (batch_size, hidden_dim)
                else:
                    # Only one token, use it
                    token = x[:, 0, :]
            else:
                raise ValueError(f"Unknown token_mode: {token_mode}")
        elif len(x.shape) == 2:
            # Already 2D: (batch_size, hidden_dim) or (seq_len, hidden_dim)
            ic(f"2D x: {x.shape}")
            token = x
        else:
            # Flatten to 2D if needed
            ic(f"Flattened x: {x.shape}")
            x = x.view(-1, x.shape[-1])
            token = x

        return token

def compute_principal_components_per_layer(task_sVs):
    """Compute first principal component for each layer from task_sVs.
    
    Args:
        task_sVs: List of dictionaries, each dict has layer_name -> sV matrix
                  Each sV matrix has shape [num_components, hidden_dim]
    
    Returns:
        principal_components: Dict {layer_name: List[principal_component]} 
                             where each principal_component is the first column of sV
    """
    principal_components = {}
    
    # task_sVs is a list of dictionaries, one per adapter
    # Each dictionary has layer_name -> sV matrix
    if len(task_sVs) == 0:
        ic("No task_sVs provided")
        return principal_components
    
    # Get all layer names from first adapter
    layer_names = list(task_sVs[0].keys())
    
    for layer_name in layer_names:
        # ic(f"Processing layer: {layer_name}")
        principal_components[layer_name] = []
        
        # Extract first principal component from each adapter's sV for this layer
        for adapter_idx, task_sV_dict in enumerate(task_sVs):
            if layer_name in task_sV_dict:
                sV = task_sV_dict[layer_name]  # Shape: [num_components, hidden_dim]
                # First principal component is the first column (or first row depending on orientation)
                # Assuming sV is [num_components, hidden_dim], first PC is sV[0, :]
                if len(sV.shape) == 2:
                    pc = sV[0, :].clone()  # First row (first principal component)
                else:
                    pc = sV.flatten()
                
                # Normalize
                pc = pc / (pc.norm() + 1e-8)
                principal_components[layer_name].append(pc)
    
    print(f"Computed principal components for {len(principal_components)} layers")
    return principal_components

def wasserstein_distance_1d(x, y):
    """Compute 1D Wasserstein distance (Earth Mover's Distance) between two vectors.
    
    For 1D distributions, Wasserstein-1 distance is the L1 distance between sorted values.
    
    Args:
        x: First vector, shape [hidden_dim]
        y: Second vector, shape [hidden_dim]
    
    Returns:
        distance: Wasserstein-1 distance (scalar)
    """
    # Sort both vectors
    x_sorted = torch.sort(x)[0]
    y_sorted = torch.sort(y)[0]
    # Compute L1 distance between sorted vectors
    distance = torch.mean(torch.abs(x_sorted - y_sorted))
    return distance

def mahalanobis_distance(x, y, cov_inv):
    """Compute Mahalanobis distance between two vectors.
    
    Mahalanobis distance: sqrt((x - y)^T * S^(-1) * (x - y))
    where S is the covariance matrix.
    
    Args:
        x: First vector, shape [hidden_dim]
        y: Second vector, shape [hidden_dim]
        cov_inv: Inverse covariance matrix, shape [hidden_dim, hidden_dim]
    
    Returns:
        distance: Mahalanobis distance (scalar)
    """
    diff = x - y  # [hidden_dim]
    # Compute (x - y)^T * S^(-1) * (x - y)
    quad_form = torch.matmul(torch.matmul(diff.unsqueeze(0), cov_inv), diff.unsqueeze(1))  # [1, 1]
    distance = torch.sqrt(quad_form.squeeze() + 1e-8)  # Add small epsilon for numerical stability
    return distance

def compute_similarities(inp_token, stacked_pcs, similarity_metric='cosine'):
    """Compute similarities between input token and principal components using specified metric.
    
    Args:
        inp_token: Token from layer input, shape [batch_size, hidden_dim] or [hidden_dim]
        stacked_pcs: Stacked principal components, shape [num_adapters, hidden_dim]
        similarity_metric: Metric to use ('cosine', 'wasserstein', 'mahalanobis')
    
    Returns:
        similarities: Similarity scores, shape [num_adapters]
    """ 
    device = inp_token.device
    
    if similarity_metric == 'cosine':
        # Cosine similarity
        if len(inp_token.shape) == 2:
            # [batch_size, hidden_dim] - compute mean similarity across batch
            stacked_pcs_expanded = stacked_pcs.unsqueeze(0).expand(inp_token.shape[0], -1, -1)  # [batch_size, num_adapters, hidden_dim]
            inp_token_expanded = inp_token.unsqueeze(1).expand(-1, stacked_pcs.shape[0], -1)  # [batch_size, num_adapters, hidden_dim]
            similarities = F.cosine_similarity(inp_token_expanded, stacked_pcs_expanded, dim=2).abs()  # [batch_size, num_adapters]
            similarities = similarities.mean(dim=0)  # [num_adapters] - average across batch
        else:
            # [hidden_dim] - single token
            inp_token_expanded = inp_token.unsqueeze(0).expand(stacked_pcs.shape[0], -1)  # [num_adapters, hidden_dim]
            similarities = F.cosine_similarity(inp_token_expanded, stacked_pcs, dim=1).abs()  # [num_adapters]
    
    elif similarity_metric == 'wasserstein':
        # Wasserstein distance (convert to similarity by using negative distance or 1/(1+distance))
        if len(inp_token.shape) == 2:
            # [batch_size, hidden_dim] - compute mean distance across batch
            distances = []
            for batch_idx in range(inp_token.shape[0]):
                batch_distances = []
                for adapter_idx in range(stacked_pcs.shape[0]):
                    dist = wasserstein_distance_1d(inp_token[batch_idx], stacked_pcs[adapter_idx])
                    batch_distances.append(dist)
                distances.append(torch.stack(batch_distances))
            distances = torch.stack(distances)  # [batch_size, num_adapters]
            distances = distances.mean(dim=0)  # [num_adapters] - average across batch
        else:
            # [hidden_dim] - single token
            distances = []
            for adapter_idx in range(stacked_pcs.shape[0]):
                dist = wasserstein_distance_1d(inp_token, stacked_pcs[adapter_idx])
                distances.append(dist)
            distances = torch.stack(distances)  # [num_adapters]
        
        # Convert distance to similarity: use 1/(1+distance) so higher similarity = lower distance
        # Add small epsilon to avoid division by zero
        similarities = 1.0 / (1.0 + distances + 1e-8)
    
    elif similarity_metric == 'mahalanobis':
        # Mahalanobis distance (convert to similarity by using 1/(1+distance))
        # Compute covariance matrix from all principal components
        # stacked_pcs: [num_adapters, hidden_dim]
        # Center the data (subtract mean)
        mean_pc = stacked_pcs.mean(dim=0, keepdim=True)  # [1, hidden_dim]
        centered_pcs = stacked_pcs - mean_pc  # [num_adapters, hidden_dim]
        
        # Compute covariance matrix: (1/(n-1)) * X^T * X
        n = stacked_pcs.shape[0]
        if n > 1:
            cov = torch.matmul(centered_pcs.T, centered_pcs) / (n - 1)  # [hidden_dim, hidden_dim]
        else:
            # If only one sample, use identity matrix
            cov = torch.eye(stacked_pcs.shape[1], device=device, dtype=stacked_pcs.dtype)
        
        # Add small regularization term to ensure invertibility
        reg_term = torch.eye(cov.shape[0], device=device, dtype=cov.dtype) * 1e-6
        cov_reg = cov + reg_term
        
        # Compute inverse covariance matrix
        try:
            cov_inv = torch.linalg.inv(cov_reg)  # [hidden_dim, hidden_dim]
        except:
            # If inversion fails, use pseudo-inverse
            cov_inv = torch.linalg.pinv(cov_reg)
        
        # Compute Mahalanobis distances
        if len(inp_token.shape) == 2:
            # [batch_size, hidden_dim] - compute mean distance across batch
            distances = []
            for batch_idx in range(inp_token.shape[0]):
                batch_distances = []
                for adapter_idx in range(stacked_pcs.shape[0]):
                    dist = mahalanobis_distance(inp_token[batch_idx], stacked_pcs[adapter_idx], cov_inv)
                    batch_distances.append(dist)
                distances.append(torch.stack(batch_distances))
            distances = torch.stack(distances)  # [batch_size, num_adapters]
            distances = distances.mean(dim=0)  # [num_adapters] - average across batch
        else:
            # [hidden_dim] - single token
            distances = []
            for adapter_idx in range(stacked_pcs.shape[0]):
                dist = mahalanobis_distance(inp_token, stacked_pcs[adapter_idx], cov_inv)
                distances.append(dist)
            distances = torch.stack(distances)  # [num_adapters]
        
        # Convert distance to similarity: use 1/(1+distance) so higher similarity = lower distance
        # Add small epsilon to avoid division by zero
        similarities = 1.0 / (1.0 + distances + 1e-8)
    
    else:
        raise ValueError(f"Unknown similarity metric: {similarity_metric}. Choose from ['cosine', 'wasserstein', 'mahalanobis']")
    
    return similarities

def topk_similar_mask_per_layer(inp_token, principal_components_list, topK=10, similarity_threshold=0.01, similarity_metric='cosine'):
    """Get mask for topK similar adapters based on input token and principal components.
    
    Args:
        inp_token: Token from layer input, shape [batch_size, hidden_dim] or [hidden_dim]
        principal_components_list: List of principal components, one per adapter, each shape [hidden_dim]
        topK: Number of top adapters to select
        similarity_threshold: Minimum similarity threshold
        similarity_metric: Metric to use for similarity computation. Options:
            - 'cosine': Cosine similarity (default)
            - 'wasserstein': Wasserstein-1 distance converted to similarity (1/(1+distance))
            - 'mahalanobis': Mahalanobis distance converted to similarity (1/(1+distance))
    
    Returns:
        mask: Boolean mask of shape [num_adapters] indicating selected adapters
    """
    if len(principal_components_list) == 0:
        ic("No principal components provided")
        return torch.zeros(0, dtype=torch.bool, device=inp_token.device)
    
    # Stack principal components: [num_adapters, hidden_dim]
    stacked_pcs = torch.stack(principal_components_list).to(inp_token.device)
    
    # Compute similarities using specified metric
    similarities = compute_similarities(inp_token, stacked_pcs, similarity_metric=similarity_metric)
    
    # Select top-k adapters
    if len(similarities) == 0:
        return torch.zeros(len(principal_components_list), dtype=torch.bool, device=inp_token.device)
    
    # Sort by similarity (descending)
    sorted_indices = torch.argsort(similarities, descending=True)
    
    # Create mask for top-k above threshold
    mask = torch.zeros(len(principal_components_list), dtype=torch.bool, device=inp_token.device)
    selected_count = 0
    for idx in sorted_indices:
        if similarities[idx] >= similarity_threshold and selected_count < topK:
            mask[idx] = True
            selected_count += 1
    
    return mask    
    
def print_confusion_matrix(test_confusion, dataset_name, class_names=None):
    """
    Print confusion matrix as a nicely formatted contingency table.
    
    Args:
        test_confusion: List of accuracies for each class
        dataset_name: Name of the dataset
        class_names: Optional list of class names
    """
    if not test_confusion or len(test_confusion) == 0:
        print(f"No confusion matrix data available for {dataset_name}")
        return
    
    num_classes = len(test_confusion)
    
    # Generate class names if not provided
    if class_names is None:
        if dataset_name == 'dr_regular':
            class_names = [
                'Grade 0 (No DR)',
                'Grade 1 (Mild NPDR)', 
                'Grade 2 (Moderate NPDR)',
                'Grade 3 (Severe NPDR)',
                'Grade 4 (PDR)'
            ]
        elif dataset_name == 'fundus':
            class_names = ['Normal', 'Abnormal']
        elif dataset_name == 'bus':
            class_names = ['Normal', 'Benign', 'Malignant']
        elif dataset_name == 'mammo_calc':
            class_names = ['Benign', 'Malignant']
        elif dataset_name == 'mammo_mass':
            class_names = ['Benign', 'Malignant']
        else:
            class_names = [f'Class {i}' for i in range(num_classes)]
    
    # Ensure we have the right number of class names
    if len(class_names) != num_classes:
        class_names = [f'Class {i}' for i in range(num_classes)]
    
    print(f"\n{dataset_name.upper()} - Per-Class Accuracy (Confusion Matrix):")
    print("=" * 60)
    
    # Print header
    print(f"{'Class':<25} {'Accuracy':<10} {'Percentage':<10}")
    print("-" * 60)
    
    # Print each class accuracy
    for i, (class_name, accuracy) in enumerate(zip(class_names, test_confusion)):
        percentage = accuracy * 100
        print(f"{class_name:<25} {accuracy:<10.4f} {percentage:<10.2f}%")
    
    # Print summary statistics
    mean_accuracy = np.mean(test_confusion)
    std_accuracy = np.std(test_confusion)
    min_accuracy = np.min(test_confusion)
    max_accuracy = np.max(test_confusion)
    
    print("-" * 60)
    print(f"{'MEAN':<25} {mean_accuracy:<10.4f} {mean_accuracy*100:<10.2f}%")
    print(f"{'STD':<25} {std_accuracy:<10.4f} {std_accuracy*100:<10.2f}%")
    print(f"{'MIN':<25} {min_accuracy:<10.4f} {min_accuracy*100:<10.2f}%")
    print(f"{'MAX':<25} {max_accuracy:<10.4f} {max_accuracy*100:<10.2f}%")
    print("=" * 60)
