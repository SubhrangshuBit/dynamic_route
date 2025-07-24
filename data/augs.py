import torch
import torchio as tio
from PIL import Image
from torchvision import transforms
from data.datautils import ID_to_DIRNAME
from monai.transforms import CropForeground



try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
    NEAREST = InterpolationMode.NEAREST
except ImportError:
    BICUBIC = Image.BICUBIC
    NEAREST = Image.NEAREST

default_preprocessing_dict = {
    'A': {
        'pre_size': 256,
        'img_size': 224,
        'normalization': [[0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]],
    },
    'K': {
        'pre_size': 256,
        'img_size': 224,
        'normalization': [[0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]],
    },
   'oasis3': {
        'img_size': 128,
        'normalization': 'z-normalize',
    },
    'bmc': {
        'img_size': 128,
        'normalization': 'z-normalize',
    },
    'medimeta': {
        'img_size': 224,
        'normalization': [[0.5]*3, [0.5]*3],
    },
    #TODO: Add for EuroSAT and MedIMeta
}

class ToTensor:
    def __call__(self, sample):
        return torch.tensor(sample.get_fdata())

class AddChannelDim:
    def __call__(self, sample, dim=0):
        return sample.unsqueeze(dim=dim)

def empty_threshold(x):
    return x > 0

def convert_to_rgb(image):
    return image.convert("RGB")


# Standard transformations for the model
def create_standard_clip_transforms(data_name: str, resolution=224):
    if data_name not in default_preprocessing_dict:
        if ID_to_DIRNAME[data_name] not in default_preprocessing_dict:
            raise NotImplementedError(f'The dataset {data_name} is not supported')
    
    if ID_to_DIRNAME[data_name] in default_preprocessing_dict:
        config = default_preprocessing_dict[ID_to_DIRNAME[data_name]]
    else:
        config = default_preprocessing_dict[data_name]
    # Natural images
    if data_name in ['A', 'K']:
        normalize = transforms.Normalize(mean=config['normalization'][0], std=config['normalization'][1])
        base_transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=BICUBIC),
            transforms.CenterCrop(resolution)
        ])
        preprocess = transforms.Compose([
            convert_to_rgb,
            transforms.ToTensor(),
            normalize
        ])
    
    # Medical images
    elif ID_to_DIRNAME[data_name] == "medimeta":
        normalize = transforms.Normalize(mean=config['normalization'][0], std=config['normalization'][1])
        base_transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=BICUBIC),
            transforms.CenterCrop(resolution)
        ])
        preprocess = transforms.Compose([
            convert_to_rgb,
            transforms.ToTensor(),
            normalize
        ])

    elif data_name in ['oasis3', 'bmc']:
        normalize = tio.ZNormalization()
        base_transform = transforms.Compose([
            CropForeground(select_fn=empty_threshold, margin=0, k_divisible=[config["pre_size"], config["pre_size"], config["pre_size"]]),
            tio.CropOrPad((config["pre_size"], config["pre_size"], config["pre_size"])),
        ])
        preprocess = transforms.Compose([
            tio.ToCanonical(),
            ToTensor(),
            AddChannelDim(),
            normalize
        ])

    return base_transform, preprocess


def get_crop_and_flip(resolution):
    return transforms.Compose([
            transforms.RandomResizedCrop(resolution),
            transforms.RandomHorizontalFlip(),
        ])

def get_contrast_and_noise():
    return transforms.Compose(([
        transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
        transforms.RandomAutocontrast(),
    ]))
    

class MultiViewCropAndFlip:
    def __init__(self, base_transform, preprocess, crop_resolution=64, n_views=2):
        self.base_transform = base_transform
        self.preprocess = preprocess
        self.n_views = n_views
        self.crop_resolution = crop_resolution
        
    def __call__(self, x):
        image = self.preprocess(self.base_transform(x))
        # crop_and_flip = get_crop_and_flip(resolution=self.crop_resolution)
        contrast_and_noise = get_contrast_and_noise()
        views = [self.preprocess(contrast_and_noise(x)) for _ in range(self.n_views)]
        return [image] + views
    

def get_transforms(tta_module, set_id, resolution, num_views=64):
    base_transform, preprocess = create_standard_clip_transforms(data_name=set_id)
    print(f"Using {tta_module.name} TTA module.")

    if tta_module.name.lower() == "zero":
        data_transform = MultiViewCropAndFlip(
            base_transform, preprocess,
            crop_resolution=resolution,
            n_views=num_views-1
        )
    
    elif tta_module.name.lower() == "adapt":
        data_transform = MultiViewCropAndFlip(
            base_transform, preprocess,
            crop_resolution=resolution,
            n_views=num_views-1 # not required for training LoRA modules since we handle (img/aug_img,lab)
        )
    
    elif tta_module.name.lower() == "zeroshot":
        data_transform = transforms.Compose([
            base_transform,
            preprocess
        ])
    else:
        raise NotImplementedError(f"Transforms for {tta_module.name} not implemented.")

    return data_transform