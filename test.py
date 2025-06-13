import torch
from argparse import ArgumentParser
from clip.custom_clip import get_clip
parser = ArgumentParser()

def compare_models(model_1, model_2):
    models_differ = 0
    for key_item_1, key_item_2 in zip(model_1.state_dict().items(), model_2.state_dict().items()):
        if torch.equal(key_item_1[1], key_item_2[1]):
            pass
        else:
            models_differ += 1
            if (key_item_1[0] == key_item_2[0]):
                print('Mismtach found at', key_item_1[0])
            else:
                raise Exception
    if models_differ == 0:
        print('Models match perfectly! :)')

def test(args):
    clip_model = get_clip(
    'ViT-B/32',
    'openai',
    device=args.gpu,
    ctx_init="a_photo_of_a",
    freeze_text=True,
    freeze_vision=True,
    cache_text_features=True,
    use_text_templates=False,
    maple_weights=False,
    maple_seed=0
)

    pubmedclip_model = get_clip(
    'pubmedclip',
    'openai',
    device=args.gpu,
    ctx_init="a_photo_of_a",
    freeze_text=True,
    freeze_vision=True,
    cache_text_features=True,
    use_text_templates=False,
    maple_weights=False,
    maple_seed=0
)
    
    return compare_models(clip_model, pubmedclip_model)

if __name__ == '__main__':
    parser.add_argument('--gpu', type=str, default=0)
    args = parser.parse_args()
    test(args)