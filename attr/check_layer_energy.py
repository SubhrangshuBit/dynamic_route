import re
import torch
import pandas as pd
from argparse import ArgumentParser
from transformers import AutoModelForImageTextToText, AutoProcessor

from utils.io import load_config


def main(args):
    config_file = args.config_filename
    config = load_config(config_file)
    model = AutoModelForImageTextToText.from_pretrained(
        config.get("model_id", "Qwen/Qwen3.5-4B"),
        token=config.get("hf_read_token", None),
        device_map=config.get("device_map", "auto"),
        dtype=torch.bfloat16,
        ignore_mismatched_sizes=False,
        attn_implementation=config.get("attn_implementation", "eager"),
    )
    model.eval()
    all_names = [name for name, _ in model.named_modules() if name]
    patterns = [
        "model.visual.blocks.*.attn.qkv",
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
        "model.language_model.layers.*.self_attn.q_proj",
        "model.language_model.layers.*.self_attn.k_proj",
        "model.language_model.layers.*.self_attn.v_proj",
        "model.language_model.layers.*.self_attn.o_proj",
    ]
    layers = []
    for pattern in patterns:
        regex_body = re.escape(pattern).replace(r"\*", "[^.]+")
        regex = re.compile(r"(?:(?<=\.)|^)" + regex_body + r"$")
        matched = [name for name in all_names if regex.search(name)]
        if matched:
            layers.extend(matched)
        else:
            continue

    layer_energy = {}
    for name, module in model.named_modules():
        if name in layers:
            base = getattr(module, "base_layer", module)
            weight = getattr(base, "weight", None)
            W0_f = weight.data.float()
            U, S, Vh = torch.linalg.svd(W0_f, full_matrices=False)
            total_energy = torch.cumsum(S, 0) / torch.sum(S)
            spec_energy = torch.sum(total_energy <= args.energy).item()
            layer_energy[name] = [S.size()[0], spec_energy, (spec_energy * 100) / S.size()[0]]

    layer_df = pd.DataFrame.from_dict(layer_energy, orient="index")
    layer_df.columns = ["Size", f"{args.energy * 100}% energy", "Proportion of columns"]

    print("-" * 100)
    print(layer_df)
    print("-" * 100)
    print("-" * 100)
    print("=== Statistics ====")
    print(layer_df.describe())
    print("-" * 100)
    return "Done!"


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config_filename", default="eval_config.yml")
    parser.add_argument("--energy", type=float, help="Singular energy")
    args = parser.parse_args()

    main(args)
