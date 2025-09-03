import torch
import pandas as pd
import torch.nn.functional as F
from pathlib import Path
from loralib.utils import save_lora
from .tools import (Summary, AverageMeter, ProgressMeter, 
                    accuracy, arg_in_results,)

def router(args):
    experts = []
    backbone = args.arch.replace('/', '').replace('-', '').lower()
    save_dir = f'./experts/{backbone}/'
    load_path = f'{save_dir}/{args.set_id}/{args.dataset_mode}/{args.k_shot}shots/seed{args.seed}/{backbone}_LoRA.pt'
    # load_path = f'{save_dir}/mammo_mass/pathology/{args.k_shot}shots/seed{args.seed}/{backbone}_LoRA.pt'
    
    # LoRA
    if args.route == 1:
        experts_dir = Path(save_dir)
        experts = [str(expert_file) for expert_file in experts_dir.glob(f"*/*/{args.k_shot}shots/seed{args.seed}/*_LoRA.pt") \
                   if args.set_id not in str(expert_file)]
    elif args.route == 0: # Own LoRA
        experts.append(load_path)
    elif args.route == 99: # SANITY CHECK - should route through set_id trained module
        experts_dir = Path(save_dir)
        experts = [str(expert_file) for expert_file in experts_dir.glob(f"*/*/{args.k_shot}shots/seed{args.seed}/*_LoRA.pt")]
    else:
        print("Argument choice for route type, please choose between 0: OWN, 1: ADAPT, 99: ALL")
        return None

    return experts

def create_results_filename(tta_module, args):
    alg_name = str(tta_module)
    name = f"{alg_name.lower()}_{args.arch.lower().replace('/', '-')}_{args.pretrained}" 
    if args.maple:
        name += f"_maple"
    name += f"_seed{args.seed}"
    name += f"_nviews{args.num_views}"
    name = name.replace("/", "_")
    if args.templates:
        name += f"_templates"
    return name


def augment_results(results, args):
    results = arg_in_results(results, "seed", args.seed)
    results = arg_in_results(results, "arch", args.arch)
    results = arg_in_results(results, "pretrained", args.pretrained)
    results = arg_in_results(results, "templates", bool(args.templates))
    results = arg_in_results(results, "maple", bool(args.maple))
    return results

def train_adapt(train_loader, tta_module, args):
    # training LoRA
    count_iters = 0
    scaler = torch.cuda.amp.GradScaler()
    while count_iters < tta_module.total_iters:
        acc_train = 0
        bacc_train = 0
        loss_epoch = 0.
        tot_samples = 0
        # initialize running confusion matrix for balanced accuracy
        num_classes = None
        running_confusion = None
        tta_module.train()
        for i, (images, target) in enumerate(train_loader):

            # enable debug mode
            if args.debug_steps!=-1 and (i+1) == args.debug_steps:
                print("Debug mode is on. Quitting early...")
                break

            # move the data to the GPU
            target = target.to(args.gpu, non_blocking=True)
            images = [img.to(args.gpu, non_blocking=True) for img in images]
            images = torch.cat(images, dim=0)

            with torch.cuda.amp.autocast():
                # measure tta time with cuda events
                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start_event.record()

                # infer (no torch.no_grad, allow gradients for both vision and text)
                cosine_similarity = tta_module(images)

                # finish measuring time
                end_event.record()
                torch.cuda.synchronize()

            # compute loss and metrics
            loss = F.cross_entropy(cosine_similarity, target.view(-1), weight=tta_module.balanced_weights.to(args.gpu).half())
            acc1, _ = accuracy(cosine_similarity, target, topk=(1,))
            acc_train += acc1[0].item() * target.shape[0]
            loss_epoch += loss.item() * target.shape[0]
            tot_samples += target.shape[0]

            # initialize confusion matrix if needed
            if running_confusion is None:
                num_classes = cosine_similarity.shape[1]
                running_confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device=cosine_similarity.device)

            # get predicted labels
            _, pred = cosine_similarity.topk(k=1, dim=1, largest=True, sorted=True)
            pred = pred.view(-1)
            # update running balanced accuracy
            from .tools import running_balanced_accuracy
            balanced_acc, running_confusion = running_balanced_accuracy(running_confusion, target, pred)
            bacc_train += balanced_acc * target.shape[0]
            
            # optimizer and backprop step
            tta_module.optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(tta_module.optimizer)
            scaler.update()
            tta_module.scheduler.step()

            count_iters += 1
            if count_iters == tta_module.total_iters:
                break

        # if count_iters < tta_module.total_iters:
        acc_train /= tot_samples
        bacc_train /= tot_samples
        loss_epoch /= tot_samples
        current_lr = tta_module.scheduler.get_last_lr()[0]
        print('Epoch:[{}]/[{}] LR: {:.6f}, Acc: {:.4f}, BAcc: {:.4f}, Loss: {:.4f}'.format(
            count_iters,
            tta_module.total_iters,
            current_lr,
            acc_train.item() if isinstance(acc_train, torch.Tensor) else acc_train,
            bacc_train.item() if isinstance(bacc_train, torch.Tensor) else bacc_train,
            loss_epoch.item() if isinstance(loss_epoch, torch.Tensor) else loss_epoch
        ))

    # when evaluation over the shard of each rank is finished, we must gather the AverageMeters from the different ranks
    print("=> Finished training.")
    if args.results_dir is not None:
        print("=> Saving LoRA weights.")
        save_lora(args, list_lora_layers=tta_module.list_lora_layers)
    return tta_module.eval()

    
def test_time_adapt_eval(val_loader, tta_module, args):
    
    # initialize meters
    batch_time = AverageMeter('Time[s]', ':4.3f', Summary.AVERAGE)
    top1 = AverageMeter('Acc@1[%]', ':4.2f', Summary.AVERAGE)
    # top5 = AverageMeter('Acc@5[%]', ':4.2f', Summary.AVERAGE)
    # top10 = AverageMeter('Acc@10[%]', ':4.2f', Summary.AVERAGE)
    progress = ProgressMeter(
        num_batches=len(val_loader),
        meters=[batch_time, 
                top1, 
                # top5, 
                # top10
                ],
        prefix='Test: '
    )

    # reset model and switch to evaluate mode
    tta_module.eval()
    # list to store results
    df = []
    # initialize running confusion matrix for balanced accuracy
    num_classes = None
    running_confusion = None

    # iterate through the validation set
    for i, (images, target) in enumerate(val_loader):
        # enable debug mode
        if args.debug_steps!=-1 and (i+1) == args.debug_steps:
            print("Debug mode is on. Quitting early...")
            break

        # move the data to the GPU
        target = target.to(args.gpu, non_blocking=True)
        images = [img.to(args.gpu, non_blocking=True) for img in images]
        images = torch.cat(images, dim=0)

        # tta with zero temp is implemented in the forward pass of the model
        with torch.cuda.amp.autocast():
            # measure tta time with cuda events
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record()

            # actual tta here
            output = tta_module(images)

            # finish measuring time
            end_event.record()
            torch.cuda.synchronize()

        # measure accuracy
        acc1, ex_res = accuracy(output, target, topk=(1,))
        top1.update(val=acc1[0], n=1)
        df.append(ex_res)

        # initialize confusion matrix if needed
        if running_confusion is None:
            num_classes = output.shape[1]
            running_confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device=output.device)

        # get predicted labels
        _, pred = output.topk(k=1, dim=1, largest=True, sorted=True)
        pred = pred.view(-1)
        # update running balanced accuracy
        from .tools import running_balanced_accuracy
        balanced_acc, running_confusion = running_balanced_accuracy(running_confusion, target, pred)

        # measure elapsed time and display updates
        batch_time.update(start_event.elapsed_time(end_event)/1000, n=1)
        if (i+1) % args.print_freq == 0 or (i+1) == len(val_loader):
            progress.display(i+1)

    # when evaluation over the shard of each rank is finished, we must gather the AverageMeters from the different ranks
    print("=> Finished evaluation.")
    results_dict = dict(zip([m.name for m in progress.meters], [m.avg for m in progress.meters]))
    results_dict["BalancedAcc[%]"] = balanced_acc
    df = pd.DataFrame(df)
    return df, results_dict