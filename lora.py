import torch
import torch.nn.functional as F

from utils import *
from tqdm.auto import tqdm
from loralib import layers as lora_layers
from loralib.utils import mark_only_lora_as_trainable, apply_lora, get_lora_parameters, lora_state_dict, save_lora, load_lora

def evaluate_lora(args, tta_module, loader):
    tta_module.eval()
    
    with torch.no_grad():
        for i, (images, target) in enumerate(loader):
            # move the data to the GPU
            target = target.to(args.gpu, non_blocking=True)
            images = [img.to(args.gpu, non_blocking=True) for img in images]
            images = torch.cat(images, dim=0)
            with torch.cuda.amp.autocast():
                output = tta_module(images)
                torch.cuda.synchronize()
            acc1, ex_res = accuracy(output, target, topk=(1,))

    return acc1


def run_lora(
        args,  
        tta_module,
        data_loader,
        ):
    
    VALIDATION = False
    list_lora_layers = apply_lora(args, tta_module)
    tta_module = tta_module.cuda()
    
    if args.eval_only:
        load_lora(args, list_lora_layers)
        acc_test = evaluate_lora(args, tta_module, data_loader)
        print("**** Test accuracy: {:.2f}. ****\n".format(acc_test))
        return

    # mark the trainable weights
    mark_only_lora_as_trainable(tta_module, bias="lora_only")
    total_iters = args.n_iters * args.shots

    # optimizer
    optimizer = torch.optim.AdamW(
        get_lora_parameters(tta_module), 
        weight_decay=1e-2,
        betas=(0.9, 0.999), 
        lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)
    
    # training LoRA
    count_iters = 0
    scaler = torch.cuda.amp.GradScaler()
    while count_iters < total_iters:
        acc_train = 0
        loss_epoch = 0.
        tot_samples = 0
        tta_module.train()
        for i, (images, target) in enumerate(tqdm(data_loader)):
            # move the data to the GPU
            target = target.to(args.gpu, non_blocking=True)
            images = [img.to(args.gpu, non_blocking=True) for img in images]
            images = torch.cat(images, dim=0)

            # infer
            cosine_similarity = tta_module(images)

            # compute loss and metrics
            loss = F.cross_entropy(cosine_similarity, target)
            acc1, ex_res = accuracy(cosine_similarity, target, topk=(1,))
            acc_train += acc1
            loss_epoch += loss.item() * target.shape[0]
            tot_samples += target.shape[0]
            
            # optimizer and backprop step
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            count_iters += 1
            
            if count_iters == total_iters:
                break
            
        if count_iters < total_iters:
            acc_train /= tot_samples
            loss_epoch /= tot_samples
            current_lr = scheduler.get_last_lr()[0]
            print('LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}'.format(current_lr, acc_train, loss_epoch))

        
        # # Eval
        # if VALIDATION:
        #     clip_model.eval()
        #     acc_val = evaluate_lora(args, clip_model, val_loader, dataset)
        #     print("**** Val accuracy: {:.2f}. ****\n".format(acc_val))
        
    
    # acc_test = evaluate_lora(args, clip_model, test_loader, dataset)
    # print("**** Final test accuracy: {:.2f}. ****\n".format(acc_test))
    
    if args.save_path != None:
        save_lora(args, list_lora_layers)
    return