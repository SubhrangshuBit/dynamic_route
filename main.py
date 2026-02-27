import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
print("[debug] batch job id:", os.environ.get("JOB_ID"))
print("[debug] CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
import sys, traceback
import numpy as np
# from collections import Counter
import copy
import csv
import pandas as pd
import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import instantiate, get_class, get_original_cwd
from pathlib import Path
import logging
logging.getLogger("root").setLevel(logging.ERROR)
logging.getLogger("PyRuSH").setLevel(logging.WARNING)
import wandb
import torch
print("[debug] torch.cuda.device_count:", torch.cuda.device_count())
import torch.distributed as dist
import datetime

from omegaconf import OmegaConf
from config import MyConfig

from utils import ops
from utils.dist_utils import maybe_init_dist_for_legacy
from utils.data_utils import patient_level_split
from eval.compute_metrics import build_compute_metrics_from_cfg
from transformers import GenerationConfig, TrainerCallback
from trainer.callbacks import SimpleWandbCallback, reset_callback, MemoryUsageCallback
from trainer.callbacks import MetaCollectCallbackDDPSafe as MetaCollectCallback
from trainer.vlm_trainer import VLMTrainer
from models.modeling_cls import VLMConfig, VLMForCausalLM

from icecream import ic, install
install()

ic.configureOutput(includeContext=True)
import inspect

from accelerate import Accelerator

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from loguru import logger
logger.disable("PyRuSH")

cs = ConfigStore.instance()
cs.store(name="my_config", node=MyConfig)


def build_datasets(datasetcfg: MyConfig):
    ds_cfg = datasetcfg.cfg
    if not ds_cfg.test_name:
        ds_cfg.test_name = ds_cfg.name
    
    keys = ds_cfg.img_modal
    # train_transforms = transformsFuncd('train', ds_cfg.img_size, keys=keys, allow_missing_keys=True, normalize=True, segmentation=ds_cfg.load_segmentations)
    # test_transforms = transformsFuncd('test', ds_cfg.img_size, keys=keys, allow_missing_keys=True, normalize=True, segmentation=ds_cfg.load_segmentations)
    train_transforms, test_transforms = None, None
    split_ratio = ds_cfg.split_ratio
    
    build_dset = instantiate(datasetcfg)
    ic(build_dset)


    train_dset, val_dset, test_dset = None, None, None
    ic(datasetcfg, ds_cfg)
    if ds_cfg.val_path or ds_cfg.test_path:
        ic(ds_cfg.apply_mask)
        if ds_cfg.train_path:
            train_dset = build_dset(split="train", transform=train_transforms)
            train_dset.get_data_stats()

        if ds_cfg.val_path:
            val_dset = build_dset(split="val", transform=test_transforms)
            val_dset.get_data_stats()


        if ds_cfg.test_path:
            test_dset = build_dset(split="test", transform=test_transforms)

    else:
        if ds_cfg.data_split:
            dset = build_dset(split="train", transform=train_transforms)
            ic(len(dset))
            dset.get_data_stats()
            # for idx in range(len(dset)):
            #     dset.data[idx]['visit'] = json.dumps(dset.data[idx]['visit'], ensure_ascii=False)
            # idDescriptor = "NACCID" if "nacc" in self.datasetcfg.name.lower() else "ID" 
            idDescriptor = "ID"
            train_data, val_data, test_data = patient_level_split(dset, split_ratio, criterion="mode", seed=ds_cfg.seed, idDescriptor=idDescriptor)

            ds_cfg.train_path = f"./data/{ds_cfg.name}_{'_'.join(ds_cfg.img_modal)}_patients_train.csv"
            train_list = copy.deepcopy(train_data)
            
            train_df = pd.DataFrame(train_data)
            train_df.to_csv(ds_cfg.train_path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator='\n')        
            ds_cfg.val_path = f"./data/{ds_cfg.name}_{'_'.join(ds_cfg.img_modal)}_patients_val.csv"
            val_list = copy.deepcopy(val_data)
            
            val_df = pd.DataFrame(val_data)
            ic(train_df.columns, val_df.columns)
            val_df.to_csv(ds_cfg.val_path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator='\n')        
            
            ds_cfg.test_path = f"./data/{ds_cfg.name}_{'_'.join(ds_cfg.img_modal)}_patients_test.csv"
            test_list = copy.deepcopy(test_data)
            test_df = pd.DataFrame(test_data)
            test_df.to_csv(ds_cfg.test_path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator='\n')
            ic(len(train_list), len(val_list), len(test_list))
            del dset
            
            ic(train_list[0], val_list[0], test_list[0])
            datasetcfg.cfg = ds_cfg
            build_dset = instantiate(datasetcfg)
            train_dset = build_dset(datalist=train_list, split="train", transform=train_transforms)

            val_dset = build_dset(datalist=val_list, split="val", transform=test_transforms)

            test_dset = build_dset(datalist=test_list, split="test", transform=test_transforms)

        else:

            train_dset = build_dset(split="train", transform=train_transforms)

            if ds_cfg.val_path:
                val_dset = build_dset(split="val", transform=test_transforms)
            
            if ds_cfg.test_path:
                test_dset = build_dset(split="test", transform=test_transforms)

        if train_dset:
            train_dset.get_data_stats()
        if val_dset:
            val_dset.get_data_stats()
        
    if test_dset:
        test_dset.get_data_stats()
    
    return train_dset, val_dset, test_dset
        

def build_collator(cfg: MyConfig, tokenizer):
    try:
        collator_ctor = instantiate(cfg)
        collator = collator_ctor(tokenizer=tokenizer)
        
    except Exception as e:
        try:
            print("Collator instantiation failed.\nConfig was:\n",
                OmegaConf.to_yaml(cfg, resolve=True))
        except:
            print("Collator instantiation failed.\nConfig was:\n",
                cfg)
        raise e
    print(type(collator), callable(collator))
    assert callable(collator), "collator must be callable"

    assert callable(collator) and not inspect.isclass(collator)

    return collator

def build_model(cfg: MyConfig, device_map=None):
    resume_ckpt = cfg.train.resume_model or cfg.train.logdir if cfg.train.resume_train else None
    ic(resume_ckpt)
    llm_config_override = None if not resume_ckpt else VLMConfig.from_pretrained(resume_ckpt)
    # llm_config_override = None
    try:
        pipeline = instantiate(cfg.pipeline, build_for_pretrained=bool(resume_ckpt), llm_config_override=llm_config_override, do_train=cfg.trainer.args.do_train, defer_llm_init=bool(resume_ckpt))
    except Exception as e:
        print("Pipeline instantiation failed.\nConfig was:\n",
            OmegaConf.to_yaml(cfg.pipeline, resolve=True))
        raise
    
    if resume_ckpt:
        print(f"Loading model from checkpoint: {resume_ckpt}")
        
        model = VLMForCausalLM.load_pretrained_clean(
            resume_ckpt,
            pipeline,
            enforce_vocab_match=False,
        )
            
    else:
        config = VLMConfig()
        model = VLMForCausalLM(config, pipeline)
        ic(pipeline.defer_llm_init, type(pipeline.llm))
        ic(type(model.pipeline.llm))
        # strategy = "adapters" if cfg.pipeline.cfg.llm.use_lora else "merged"
        # model.save_pretrained_clean(cfg.train.logdir, strategy=strategy, base_model_id=cfg.pipeline.cfg.llm.name)

    ic(type(model))
    return model
    
def build_args(cfg: MyConfig):
    visionarch = cfg.pipeline.cfg.visionmodel._target_.split(".")[-1]
    cfg.trainer.args.output_dir = cfg.train.logdir or os.path.join(
        "checkpoints",
        f"{cfg.dataset.cfg.name}_{'_'.join(cfg.dataset.cfg.img_modal)}{cfg.dataset.cfg.stripped}",
        f"{visionarch}_{cfg.pipeline.cfg.llm.name.split('/')[-1]}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(cfg.trainer.args.output_dir, exist_ok=True)
    logging.info(f"Output directory: {cfg.trainer.args.output_dir}")

    # print(inspect.signature(TrainingArguments.__init__))

    if not cfg.logging.wandb.use_wandb:
        cfg.trainer.args.report_to = ["none"]
    else:
        cfg.trainer.args.report_to = "wandb"
    
    if cfg.test:
        cfg.trainer.args.do_train = False
        cfg.trainer.args.do_eval = False
        cfg.trainer.args.do_predict = True
    else:
        cfg.trainer.args.do_train = True
        cfg.trainer.args.do_eval = True
        cfg.trainer.args.do_predict = False

    args = instantiate(cfg.trainer.args)

    return args

def _main(cfg: MyConfig):
    # prove we got here
    if cfg.train.debug:
        ic.enable()
    else:
        ic.disable()
    acc = Accelerator()
    local_rank = acc.local_process_index
    device_map = {"": local_rank}

    if cfg.hardware.multi_gpus == 'legacy_ddp':
        print('init_dist? ', maybe_init_dist_for_legacy(cfg.hardware))

    print(f"[RANK {os.getenv('RANK')} / LOCAL_RANK {os.getenv('LOCAL_RANK')}] "
      f"CVD={os.getenv('CUDA_VISIBLE_DEVICES')} torch.cuda.device_count()={torch.cuda.device_count()}",
      flush=True)
    
    print(">> entered main", flush=True)
    seed = ops.default(cfg.train.seed, np.random.randint(1000, 1000000))
    ops.set_seeds(seed)
    # dump config (avoid resolving if that crashes)
    try:
        print(OmegaConf.to_yaml(cfg, resolve=True))
    except Exception:
        print("Config dump (unresolved):")
        print(OmegaConf.to_yaml(cfg, resolve=False))

    # sanity check the pipeline target *before* instantiate
    try:
        print("pipeline._target_ =", cfg.pipeline._target_)
        cls = get_class(cfg.pipeline._target_)
        print("loaded class:", cls)
    except Exception:
        print("Failed to import pipeline class:")
        traceback.print_exc()
        sys.exit(1)


    try:
        args = build_args(cfg)
        train_dset, val_dset, test_dset = build_datasets(cfg.dataset)
        ic(train_dset is None, val_dset is None, test_dset is None)
        model = build_model(cfg, device_map=device_map)
        collator = build_collator(cfg.collator, model.pipeline.tokenizer)
        print("pipeline instantiated:", type(model))
    except Exception:
        print("Pipeline instantiation failed. Node was:")
        try:
            print(OmegaConf.to_yaml(cfg.pipeline, resolve=True))
        except Exception:
            print(OmegaConf.to_yaml(cfg.pipeline, resolve=False))
        traceback.print_exc()
        sys.exit(1)

    
    optimizer = None
    lr_scheduler = None


    resume_ckpt = cfg.train.resume_model or cfg.train.logdir if cfg.train.resume_train else None
    model.config.use_cache = False
    gen_cfg = GenerationConfig(
        **cfg.eval.decoding,
        eos_token_id=model.pipeline.tokenizer.eos_token_id,
        pad_token_id=model.pipeline.tokenizer.pad_token_id or model.pipeline.tokenizer.eos_token_id,
    )
    # test_dset.data = test_dset.data[:2]
    ic(model.generation_config)
    model.generation_config = gen_cfg
    ic(model.generation_config)

    if cfg.test:
        OmegaConf.save(cfg, os.path.join(args.output_dir, f"{cfg.dataset.cfg.test_name}_test_config.yaml"))
    else:
        OmegaConf.save(cfg, os.path.join(args.output_dir, "config.yaml"))


    metrics_handler = build_compute_metrics_from_cfg(cfg.eval, model.pipeline.tokenizer)
    if cfg.test:
        test_dset.get_data_stats()
        trainer = instantiate(
            cfg.trainer,
            model=model,
            eval_dataset=test_dset,
            data_collator=collator,
            compute_metrics=metrics_handler.compute,
            optimizers=(optimizer, lr_scheduler),
        )
        # ic(trainer.model.generation_config)
        ic(trainer.args)
        
        #### ADD CALLBACKS
        trainer.add_callback(SimpleWandbCallback(cfg))
        callback = MetaCollectCallback(modalities_order=cfg.dataset.cfg.img_modal, collect_qa=bool("QA" in cfg.dataset.cfg.name))
        trainer.add_callback(callback)
        trainer.model.pipeline.set_eval_mode()

        if "randomly_sampled" in cfg.dataset.cfg.test_path:
            save_path = os.path.join(trainer.args.output_dir, f"{cfg.dataset.cfg.test_name}_test_predictions_{cfg.dataset.cfg.test_path.replace('.json', '').split('_')[-1]}.csv")
        else:
            save_path = os.path.join(trainer.args.output_dir, f"{cfg.dataset.cfg.test_name}_test_predictions.csv")
        ic(save_path)
        trainer.predict_in_chunks(
            test_dset,
            cfg.eval,
            chunk_size=cfg.eval.predict_chunk_size,
            save_path=save_path,
            meta_callback_fn=callback,
            reset_fn=reset_callback,
            resume=True
            )
        # meta = callback.buffer
        # ic(meta)
        if dist.is_initialized():
            print(f"[rank {dist.get_rank()}] backend={dist.get_backend()} ready_after_predict=True", flush=True)

        
    else:
        trainer = instantiate(
            cfg.trainer,
            model=model,
            train_dataset=train_dset,
            eval_dataset=val_dset,
            data_collator=collator,
            compute_metrics=metrics_handler.compute,
            optimizers=(optimizer, lr_scheduler),
            skip_model_load_on_resume=True,
        )

        ic(trainer.args)
        
        #### ADD CALLBACKS
        trainer.add_callback(SimpleWandbCallback(cfg))

        # memcallback = MemoryUsageCallback(every_n_steps=10, print_cuda=True)
        # trainer.add_callback(memcallback)
                
        logging.info("Starting trainer.train()...")

        ic(trainer.state.global_step)
        print("resume_ckpt at call site:", resume_ckpt)
        trainer.train(resume_from_checkpoint=resume_ckpt) # finetune from checkpoint without having to load the optimizer/scheduler states
        # trainer.save_model(trainer.args.output_dir)

        trainer.evaluate()

    if cfg.logging.wandb.use_wandb:
        wandb.finish()

@hydra.main(version_base=None, config_path="configs", config_name="main_cfg")
def main(cfg: MyConfig) -> None:
    if cfg.logging.wandb.use_wandb and cfg.logging.wandb.sweep_id:
        wandb.agent(cfg.logging.wandb.sweep_id, function=lambda: _main(cfg), count=1)
    else:
        _main(cfg)

if __name__ == "__main__":
    main()