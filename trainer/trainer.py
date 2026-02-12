import os
import io
import numpy as np
import nibabel as nib
import monai
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.cuda.amp import GradScaler
import json
import pandas as pd
import copy
import time
import datetime
from tqdm import tqdm
import logging
from utils import ops
from config import MyConfig
from omegaconf import OmegaConf
import wandb
import tempfile

from torch.utils.data import DataLoader, DistributedSampler, RandomSampler
from utils.data_utils import AverageMeter, rand_bbox, patient_level_split, MultiEpochsDataLoader, get_sampler
from utils.dist_utils import is_main_process
from utils.ops import set_seeds

from data.multimodal_dataset import MultimodalImageTextContrastiveDataset
from data.bmc import BMCDataset
from data.nacc import NACCDataset

import models

from icecream import ic, install
from utils.lr_scheduler import WarmupCosineSchedule
from timm.scheduler import CosineLRScheduler
from data.transforms import transformsFuncd
from eval.llm_metrics import compute_scores_and_save

install()
ic.configureOutput(includeContext=True)


class Trainer:
    def __init__(self, cfg: MyConfig) -> None:
        self.cfg = cfg
        self.debug = self.cfg.train.debug

        self.use_ddp = (cfg.hardware.multi_gpus == "ddp") and torch.cuda.is_available()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0)) if self.use_ddp else 0
        self.global_rank = int(os.environ.get("RANK", 0)) if self.use_ddp else 0
        self.acc_metric = None

        if self.use_ddp:
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.device = ops.get_device(self.cfg.hardware.device)

        # self.shuffle_all = "SHUFFLE_ALL"

        self.seed = ops.default(self.cfg.train.seed, np.random.randint(1000, 1000000))
        set_seeds(self.seed)
        self.use_amp = not self.cfg.train.noamp
        

        if self.cfg.train.resume_train:
            if self.cfg.train.resume_model is None:
                self.cfg.train.resume_model = os.path.join(self.cfg.train.logdir, f"model{self.cfg.eval.suffix}.pt")
            else:
                self.cfg.train.logdir = os.path.dirname(self.cfg.train.resume_model)
                self.cfg.eval.suffix = os.path.basename(self.cfg.train.resume_model).replace("model", "").replace(".pt", "")
                
        self._init_logger()
        ic(self.cfg.train.resume_train, self.cfg.train.resume_model, self.cfg.train.logdir, self.cfg.eval.save_path)        
        
        
        self._build_pipeline()
        self._build_dataset()
        
        ic(wandb.config)
        ic(self.cfg)
        self._build_optimizer()
        self._build_scheduler()
        self._init_loss()
        # exit()
        ic(sum(p.numel() for p in list(self.model.parameters()) if p.requires_grad))
        self.model.cuda(self.device)

        if self.use_ddp:
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.model = DistributedDataParallel(self.model, device_ids=[self.device],
                                        output_device=self.device,)

        self.start_epoch = 0
        ic(self.cfg.train.resume_train, self.cfg.train.resume_model, self.cfg.train.logdir, self.cfg.eval.save_path)
        if self.cfg.train.resume_train:
            resume_path = self.cfg.train.resume_model
            self._load_model(resume_path)


    def _save_checkpoints(self, save_dict):
        epoch = save_dict['epoch']
        self._save_checkpoints_helper(save_dict, "")            

        if 'val_loss' in save_dict and save_dict['val_loss'] < self.best_val:
            self.best_val = save_dict['val_loss']
            self._save_checkpoints_helper(save_dict, "_best")            
            print('Saved best loss model!')

        if 'balacc' in save_dict and save_dict['balacc'] > self.best_balacc:
            self.best_balacc = save_dict['balacc']
            self._save_checkpoints_helper(save_dict, "_bestbalacc")
            print('Saved best balacc model!')

        if 'F1' in save_dict and save_dict['F1'] > self.best_f1:
            self.best_f1 = save_dict['F1']
            self._save_checkpoints_helper(save_dict, "_bestf1")
            print('Saved best F1 model!')
        
        if epoch % self.cfg.eval.every_n_epochs == 0:
            self._save_checkpoints_helper(save_dict, f"_epoch{epoch}")


    def _save_checkpoints_helper(self, save_dict, suffix):
        file_name = os.path.join(self.cfg.train.logdir, f'model{suffix}.pt')
        
        if not self.cfg.logging.wandb.sweep_id:
            torch.save(save_dict, file_name)
        else:
            with tempfile.NamedTemporaryFile(suffix=".pt") as tmp_file:
                torch.save(save_dict, tmp_file.name) 
                tmpfile_path = tmp_file.name
                sweep_id = self.cfg.logging.wandb.sweep_id.split("/")[-1]
                artifact = wandb.Artifact(name=f"model{suffix}_{sweep_id}", type="model")
                artifact.add_file(tmpfile_path, name=f"model{suffix}_{sweep_id}.pt")
                key = "val_loss" if suffix == '_best' else "balacc" if suffix == '_bestbalacc' else "F1"
                artifact.metadata = {suffix[1:]: save_dict[key]}
                wandb.log_artifact(artifact)

    def _init_logger(self):
        if not self.cfg.train.logdir:
            self.cfg.train.logdir = os.path.join("checkpoints", f"{self.cfg.pipeline.visionmodel.arch}_{self.cfg.pipeline.llm.name.split('/')[-1]}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")

        if not self.cfg.eval.save_path:
            if self.cfg.test and self.cfg.train.resume_model:
                self.cfg.eval.save_path = os.path.dirname(self.cfg.train.resume_model)
            else:
                self.cfg.eval.save_path = self.cfg.train.logdir
       
        if dist.get_rank() == 0 and self.cfg.logging.wandb.use_wandb:
            # config = wandb.config
            
            if self.cfg.logging.wandb.run_name is None:
                self.cfg.logging.wandb.run_name = os.path.basename(self.cfg.train.logdir)

            wandb.init( 
                    # set the wandb project where this run will be logged
                    project=self.cfg.logging.wandb.project_name,
                    entity=self.cfg.logging.wandb.entity,
                    save_code=True,
                    name=self.cfg.logging.wandb.run_name,
                    settings=wandb.Settings(start_method="thread"),
                )
            ic(wandb.config)
            
            dotlist = []
            for param,val in wandb.config.items():
                ic(param,val)
                if "." in param:
                    dotlist.append(f"{param}={val}")
                else:
                    if os.path.exists(f"configs/{param}/{val}.yaml"):
                        override_cfg = OmegaConf.load(f"configs/{param}/{val}.yaml")
                        OmegaConf.update(self.cfg, param, override_cfg, force_add=True)
                    else:
                        OmegaConf.update(self.cfg, param, val, force_add=True)
                    
            self.cfg = OmegaConf.merge(self.cfg,OmegaConf.from_dotlist(dotlist))
            config = OmegaConf.to_container(
                    self.cfg, resolve=True, throw_on_missing=True
                )
            wandb.config.update(config)

            if not self.cfg.logging.wandb.sweep_id:
                wandb.run.name = self.cfg.logging.wandb.run_name
            else:
                self.cfg.train.logdir = os.path.join("checkpoints", wandb.run.name)
            # wandb.run.save()
            wandb.run.log_code(self.cfg.logging.wandb.log_code)

        if self.cfg.train.debug:
            ic.enable()
        else:
            ic.disable()
        
        ## create any directories needed for logging/saving checkpoints.
        os.makedirs(self.cfg.train.logdir, exist_ok=True)
        if not self.cfg.train.resume_train:
            OmegaConf.save(self.cfg, os.path.join(self.cfg.train.logdir, "config.yaml"))
        else:
            loadconf = OmegaConf.load(os.path.join(self.cfg.train.logdir, "config.yaml"))
            ic(loadconf)
            # assert self.cfg.pipeline == loadconf.pipeline, "Config mismatch between saved model and current config"
        
        # for key, value in wandb.config.items():
        #     if hasattr(args, key):
        #         setattr(args, key, value)


    def _build_pipeline(self):
        self.cfg.pipeline.visionmodel.modal = self.cfg.dataset.img_modal

        ## force add "img_size" to model
        if "img_size" not in self.cfg.pipeline.visionmodel:
            OmegaConf.update(self.cfg.pipeline, "visionmodel.img_size", [self.cfg.dataset.img_size], force_add=True)
        if not self.cfg.pipeline.visionmodel.num_cls and self.cfg.pipeline.visionmodel.labels:
            self.cfg.pipeline.visionmodel.num_cls = 2 if len(self.cfg.pipeline.visionmodel.labels) == 1 else len(self.cfg.pipeline.visionmodel.labels)


        clsname = getattr(models, self.cfg.pipeline.name)
        model = clsname(self.cfg.pipeline)
        
        self.model = model

    def _load_model(self, path):
        if self.cfg.eval.wandb_artifact:
            path = self._get_best_artifact(path)
            self.cfg.train.resume_model = path
            
        # checkpoint = torch.load(path, map_location=f'cuda:{self.cfg.hardware.gpu}')
        ic(path)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state_dict = {k.replace('module.', ''):v for k,v in checkpoint[self.cfg.train.checkpoint_key].items()}
        ic(checkpoint.keys())
        ic(checkpoint['epoch'])
        self.model.load_state_dict(state_dict)

        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1
        

    def _build_optimizer(self):
        params = list(self.model.parameters())
        logging.info("Trainable params: %d" % sum(p.numel() for p in params if p.requires_grad))
        logging.info("Total params: %d" % sum(p.numel() for p in params))
        # exit()
        if "betas" in self.cfg.optimizer.params:
            betas = self.cfg.optimizer.params.betas
            if isinstance(betas, list):  # Convert to tuple if needed
                self.cfg.optimizer.params.betas = tuple(betas)

            print(type(self.cfg.optimizer.params.betas))

        if self.cfg.optimizer.name == "adam":
            self.optimizer = optim.Adam(params=params, **self.cfg.optimizer.params)
        elif self.cfg.optimizer.name == "adagrad":
            self.optimizer = optim.Adagrad(params=params, **self.cfg.optimizer.params)
        elif self.cfg.optimizer.name == "adamw":
            self.optimizer = optim.AdamW(params=params, **self.cfg.optimizer.params)

        elif self.cfg.optimizer.name == "sgd":
            self.optimizer = optim.SGD(params=params, lr=self.cfg.optimizer.params.lr, momentum=self.cfg.optimizer.params.momentum, weight_decay=self.cfg.optimizer.params.weight_decay)
        else:
            raise NotImplementedError
        
        # for group in self.optimizer.param_groups:
        #     ic(group.keys())

        for group in self.optimizer.param_groups:
            if "betas" not in group:
                group["betas"] = self.cfg.optimizer.params.betas

        if self.use_amp:
            self.scaler = GradScaler(enabled=self.use_amp)

    def _build_scheduler(self):
        if self.cfg.scheduler:
            if self.cfg.scheduler.name == "warmup_cosine":
                # self.scheduler = WarmupCosineSchedule(self.optimizer, warmup_steps=self.cfg.pipeline.visionmodel.warmup_steps, t_total=self.cfg.pipeline.visionmodel.num_epochs)
                self.scheduler = WarmupCosineSchedule(self.optimizer, **self.cfg.scheduler.params)
            elif self.cfg.scheduler.name == "cosine":
                self.scheduler = CosineLRScheduler(self.optimizer, **self.cfg.scheduler.params)
            elif self.cfg.scheduler.name == "poly":
                lr = self.cfg.optimizer.params.lr
                def lambdas(epoch):
                    ic(epoch, self.cfg.train.num_epochs)
                    if self.cfg.train.num_epochs <= 100:
                        now_lr = lr
                    else:
                        progress = (np.float32(epoch) - 100.0) / (np.float32(self.cfg.train.num_epochs) - 100.0)
                        now_lr = np.power(1 - progress, 0.9)
                    return now_lr

                self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambdas)
            elif self.cfg.scheduler.name == 'warmup_poly':
                def lambdas(epoch):
                    warmup = np.float32(self.cfg.scheduler.warmup_steps)
                    lr = self.cfg.optimizer.params.lr
                    if epoch < warmup:
                        now_lr = np.float32(epoch)/warmup
                    else:
                        now_lr = np.power(1 - (np.float32(epoch) - warmup)/(np.float32(self.cfg.train.num_epochs)-warmup), 0.9)

                    return now_lr

                self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambdas)
        else:
            self.scheduler = None

    def _init_loss(self):
        self.criterion = nn.CrossEntropyLoss()
        
        

    def _build_dataset(self):
        ic(self.cfg.dataset.img_modal)
        
        
        keys = self.cfg.dataset.img_modal
        train_transforms = transformsFuncd('train', self.cfg.dataset.img_size, keys=keys, allow_missing_keys=True, normalize=True, segmentation=self.cfg.dataset.load_segmentations)
        test_transforms = transformsFuncd('test', self.cfg.dataset.img_size, keys=keys, allow_missing_keys=True, normalize=True, segmentation=self.cfg.dataset.load_segmentations)

        DATASET = MultimodalImageTextContrastiveDataset if not 'bmc' in self.cfg.dataset.name.lower() else BMCDataset
        
        split_ratio = self.cfg.dataset.split_ratio        
        if not self.cfg.dataset.test_name:
            self.cfg.dataset.test_name = self.cfg.dataset.name
        if not self.cfg.dataset.context and self.cfg.pipeline.context:
            self.cfg.dataset.context = self.cfg.pipeline.context

        if self.cfg.dataset.val_path and self.cfg.dataset.test_path:
            ic(self.cfg.dataset.apply_mask)
            self.train_dset = DATASET(self.cfg.dataset, split="train", transform=train_transforms)

            self.val_dset = DATASET(self.cfg.dataset, split="val", transform=test_transforms)
            
            ic(type(self.cfg.eval.apply_mask), self.cfg.eval.apply_mask)
            self.test_dset = DATASET(self.cfg.dataset, split="test", transform=test_transforms)

        else:
        
            dset = DATASET(self.cfg.dataset, split="train", transform=train_transforms)
            ic(len(dset))
            dset.get_data_stats()
            # idDescriptor = "NACCID" if "nacc" in self.cfg.dataset.name.lower() else "ID" 
            idDescriptor = "ID"
            train_data, val_data, test_data = patient_level_split(dset, split_ratio, criterion="mode", seed=self.cfg.dataset.seed, idDescriptor=idDescriptor)

            self.cfg.dataset.train_path = f"./data/{self.cfg.dataset.name}_{'_'.join(self.cfg.dataset.img_modal)}_patients_train.csv"
            train_list = copy.deepcopy(train_data)
            for sample in train_data:
                sample['visit'] = json.dumps(sample['visit'])
            train_df = pd.DataFrame.from_dict(train_data, orient='columns')
            train_df.to_csv(self.cfg.dataset.train_path)        
            self.cfg.dataset.val_path = f"./data/{self.cfg.dataset.name}_{'_'.join(self.cfg.dataset.img_modal)}_patients_val.csv"
            val_list = copy.deepcopy(val_data)
            for sample in val_data:
                sample['visit'] = json.dumps(sample['visit'])
            val_df = pd.DataFrame.from_dict(val_data, orient='columns')
            ic(train_df.columns, val_df.columns)
            val_df.to_csv(self.cfg.dataset.val_path)        
            self.cfg.dataset.test_path = f"./data/{self.cfg.dataset.name}_{'_'.join(self.cfg.dataset.img_modal)}_patients_test.csv"
            test_list = copy.deepcopy(test_data)
            for sample in test_data:
                sample['visit'] = json.dumps(sample['visit'])
            test_df = pd.DataFrame.from_dict(test_data, orient='columns')
            test_df.to_csv(self.cfg.dataset.test_path)
            ic(len(train_list), len(val_list), len(test_list))
            del dset
            
            ic(train_list[0], val_list[0], test_list[0])
            self.train_dset = DATASET(self.cfg.dataset, datalist=train_list, split="train", transform=train_transforms)

            self.val_dset = DATASET(self.cfg.dataset, datalist=val_list, split="val", transform=test_transforms)

            self.test_dset = DATASET(self.cfg.dataset, datalist=test_list, split="test", transform=test_transforms)
            
            ic(len(self.train_dset))

        if self.cfg.dataset.labels and self.cfg.train.sampling and self.cfg.train.sampling != "none":
            train_sampler, self.train_dset = get_sampler(self.train_dset, self.cfg.dataset.name, self.cfg.train.sampling, self.cfg.dataset.labels, self.cfg.train.batch_size, smote_strategy=self.cfg.train.smote_strategy, image_size=self.cfg.dataset.img_size, modal=self.cfg.dataset.img_modal, transformsFunc=train_transforms, cfg=self.cfg.dataset)
        else:
            if self.use_ddp:
                train_sampler = DistributedSampler(
                    self.train_dset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
                )
            else:
                train_sampler = RandomSampler(
                    self.val_dset, replacement=False
                )

        logging.info(f"Train dataset size: {len(self.train_dset)}")
        logging.info(f"Val dataset size: {len(self.val_dset)}")
        logging.info(f"Test dataset size: {len(self.test_dset)}")

        self.train_loader = MultiEpochsDataLoader(
            self.train_dset,
            batch_size=self.cfg.train.batch_size,
            sampler=train_sampler,
            num_workers=self.cfg.hardware.num_workers,
            pin_memory=True,
            # drop_last=True,
            collate_fn=self.train_dset.collate_fn,
        )

        if self.use_ddp:
            val_sampler = DistributedSampler(
                self.val_dset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False
            )
        else:
            val_sampler = RandomSampler(
                self.val_dset, replacement=False
            )

        self.val_loader = DataLoader(
                self.val_dset,
                batch_size=self.cfg.train.batch_size,
                sampler=val_sampler,
                num_workers=self.cfg.hardware.num_workers,
                pin_memory=True,
                collate_fn=self.val_dset.collate_fn,
            )

        self.test_loader = DataLoader(
            self.test_dset,
            batch_size=self.cfg.eval.batch_size,
            shuffle=False,
            num_workers=self.cfg.hardware.num_workers,
            pin_memory=True,
            collate_fn=self.test_dset.collate_fn,
        )

    def _train_epoch(self, epoch):
        self.model.train()
        self.model.is_training = True
        train_loss = AverageMeter()
        batch_time = AverageMeter()
        start = time.time()
        end = time.time()
        iter_per_epoch = self.cfg.train.iter_per_epoch
        # train_iter = iter(self.train_loader)
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step(epoch)
            step_lr = self.scheduler.get_last_lr()[0]

        for batch_idx in range(iter_per_epoch):
            ic(batch_idx)
            step = (batch_idx + 1) + epoch * iter_per_epoch
            ic(step)
            
            try:
                data = next(train_iter)
            except:
                train_iter = iter(self.train_loader)
                data = next(train_iter)
            

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                inputs, targets, masks = data[:3]
                context = data[-1] if self.cfg.pipeline.context else None
                inputs = inputs.to(self.device)
                masks = masks.to(self.device) if masks is not None else None
                outputs = self.model(inputs, mask=masks, target=targets, context=context)
                dist.barrier()
                loss = outputs['loss']
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize()            
            train_loss.update(loss.item(), inputs.size(0))
            torch.cuda.empty_cache()

            memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            etas = batch_time.avg * (iter_per_epoch - batch_idx)
            
            batch_time.update(time.time() - end)
            end = time.time()
            if is_main_process():    
                logging.info(
                    f"Train: [{epoch+1}/{self.cfg.train.num_epochs}][{batch_idx+1}/{iter_per_epoch}]\t"
                    f"eta {datetime.timedelta(seconds=int(etas))} lr {step_lr:.6f}\t"
                    f"time {batch_time.val:.4f} ({batch_time.avg:.4f})\t"
                    f"loss {train_loss.val:.4f} ({train_loss.avg:.4f})\t"
                    f"mem {memory_used:.0f}MB"
                )
                if self.cfg.logging.wandb.use_wandb:
                    wandb.log({"train_loss": train_loss.val}, step=step)

        logging.info(
            f"Train: [{epoch}/{self.cfg.train.num_epochs}][{batch_idx}/{iter_per_epoch}]\t"
            "total time: {:.4f} hours".format((end - start)/3600)
            )

        

    def _validate_epoch(self, epoch=None):
        print("Validation")
        self.model.eval()
        self.model.is_training = False
        ic(type(self.val_loader.dataset))

        val_loss_avg = AverageMeter()

        for idx, batch in enumerate(tqdm(self.val_loader, desc="Validation", disable=dist.get_rank() != 0)):
            step = (idx + 1) + epoch * self.cfg.train.iter_per_epoch
            ic(idx, batch)
            inputs, targets, masks = batch[:3] 
            context = batch[-1] if self.cfg.pipeline.context else None
            inputs = inputs.to(self.device)
            masks = masks.to(self.device) if masks is not None else None

            with torch.no_grad():
                outputs = self.model(inputs, mask=masks, target=targets, context=context)
                ic(outputs)
                val_loss_avg.update(outputs['loss'].item(), inputs.size(0))

            torch.cuda.empty_cache()

            if dist.get_rank() == 0:
                logging.info(f"Validation Loss: {outputs['loss'].item()}")
            

        if dist.get_rank() == 0:
            if epoch is not None:
                logging.info(f"Epoch {epoch+1} Validation Loss: {val_loss_avg.avg}")
            else:
                logging.info(f"Validation Loss: {val_loss_avg.avg}")
            if self.cfg.logging.wandb.use_wandb:
                wandb.log({"val_loss": val_loss_avg.avg}, step=step)

        return val_loss_avg.avg

    def evaluate(self):
        self.model.eval()
        self.model.is_training = False

        if dist.get_rank() == 0:
            logging.info("Starting evaluation...")

        # prompt = "Please analyze the provided MRI scans, looking for any imaging abnormalities, including atrophy, infarcts, micro- and macro-hemorrhages. List your observations per MRI modality in the style of radiology findings report.\n"
        prompt = "Please analyze the MRI scans and summarize your observations per MRI modality."
        
        results = []
        save_path = os.path.join(self.cfg.eval.save_path, f"results{self.cfg.eval.suffix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        for idx, batch in enumerate(tqdm(self.test_loader, desc="Evaluation", disable=dist.get_rank() != 0)):
            inputs, targets, masks, ids = batch[:4]
            context = batch[-1] if self.cfg.pipeline.context else None
            inputs = inputs.to(self.device)
            masks = masks.to(self.device) if masks is not None else None

            with torch.no_grad():
                outputs = self.model(inputs, mask=masks, context=context, prompt=prompt)
                ic(targets, outputs)

            ic(ids, len(targets), len(ids))
            for id, target, output in zip(ids, targets, outputs['captions']):
                result = compute_scores_and_save(
                            id, 
                            output, 
                            target, 
                            save_path=save_path,
                            append=True,
                            entity_level=True)
                results.append(result)

            # exit()
            del outputs
            del inputs
            del masks
            torch.cuda.empty_cache()

        if dist.get_rank() == 0:
            logging.info("Evaluation completed.")
        
        return results

    def train(self):
        if self.use_ddp:
            self.model = DistributedDataParallel(
                self.model, device_ids=[self.local_rank], find_unused_parameters=True
            )
        else:
            self.model = nn.DataParallel(self.model)

        self.best_val = float("inf")
        self.best_balacc = 0.0
        self.best_f1 = 0.0

        if dist.get_rank() == 0:
            logging.info(f"Training on {self.cfg.train.num_epochs} epochs")
            logging.info(f"Train dataset size: {len(self.train_dset)}")
            logging.info(f"Val dataset size: {len(self.val_dset)}")
            logging.info(f"Test dataset size: {len(self.test_dset)}")

        assert self.start_epoch < self.cfg.train.num_epochs, "Set num_epochs to the total number of epochs you want the model to be trained for!"
        for epoch in range(self.start_epoch, self.cfg.train.num_epochs):
            if dist.get_rank() == 0:
                logging.info(f"Epoch {epoch+1}/{self.cfg.train.num_epochs}")
            
            self._train_epoch(epoch)
            torch.cuda.empty_cache()

            save_dict = {
                'epoch': epoch,
                # 'balacc': balacc,
                # 'F1': f1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            }
            if epoch % self.cfg.eval.every_n_epochs == 0 or epoch == self.cfg.train.num_epochs - 1:
                val_loss = self._validate_epoch(epoch)
                save_dict['val_loss'] = val_loss

            torch.cuda.empty_cache()
            
            if dist.get_rank() == 0:
                self._save_checkpoints(save_dict)