import os
import torch
import argparse
import torch.utils.data
import torch.backends.cudnn as cudnn

from ttas import get_tta_module
from data import prepare_dataset
from utils.tools import (display_results, print, seed_everything)
from utils.run_utils import (router, create_results_filename, augment_results, train_adapt, test_time_adapt_eval)

def main(args):
    # reproducibility
    seed_everything(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True) # warn_only needed to allow for torch.topk
    cudnn.benchmark = True

    # create TTA-ed module
    tta_module = get_tta_module(
        args.tuner,
        **dict(
            # arch
            gpu=args.gpu,
            arch=args.arch, 
            seed=args.seed,
            model=args.model, 
            ctx_init=args.ctx_init,
            num_views=args.num_views,
            # lora - only relevant for Adapt
            r=args.r,
            lr=args.lr,
            eval=args.eval,
            alpha=args.alpha,
            params=args.params,
            k_shot=args.k_shot,
            n_iters=args.n_iters,
            encoder=args.encoder,
            position=args.position,
            dropout_rate=args.dropout_rate,
            # weights
            maple_weights=args.maple,
            pretrained=args.pretrained,
            use_templates=args.templates,
            lora_weights=router(args) if args.eval else None,
            routing_strategy=args.routing_strategy,
            )
        )
    tta_module = tta_module.to(args.gpu)
    
    # iterating through eval datasets
    set_id = args.set_id
    results = {}
    
    ##############################################
    # --------------  Evalution  -----------------
    ##############################################
    if args.eval:
        print("=> Evaluating on testset [{}]".format(set_id))

        # create dataset
        test_dataset = prepare_dataset(
            tta_module, 
            set_id, 
            args.num_views, 
            args.resolution, 
            args.dataset_mode, 
            split="test"
        )
            
        # create dataloader
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1, # episodic TTA!
            shuffle=True, # irrelevant 
            num_workers=args.workers, 
            pin_memory=True,
            drop_last=False
        )
        print("=> Number of test samples {} (# classes = {})".format(len(test_loader), len(test_dataset.classes)))

        # prepare the model for the current dataset
        # (set the class names and their embeddings for the current dataset)
        tta_module.prepare_for_training(set_id, test_dataset)
    
        # run evaluation over the dataset
        df, results[set_id] = test_time_adapt_eval(test_loader, tta_module, args)
        # log and release memory
        accs = [results[set_id][k].item() for k in results[set_id] if "Acc@1" in k]
        balanced_accs = [results[set_id][k] for k in results[set_id] if "BalancedAcc" in k]
        print(f"=> Testset [{set_id}]: Acc@1 {accs[0]:.2f} BAcc@1 {balanced_accs[0]:.2f}\n") #/ Acc@5 {accs[1]:.2f} / Acc@10 {accs[2]:.2f}
        del test_dataset, test_loader

        # create the folder
        results_dir = args.results_dir + "/" + set_id if args.debug_steps ==-1 else args.results_dir+"_debug"
        os.makedirs(results_dir, exist_ok=True)
        
        # create the filename (including parameters)
        name = create_results_filename(tta_module, args)
        output_path = os.path.join(results_dir, f"{name}.csv")
        
        results = augment_results(results, args)
        display_results(results, save_to=output_path)

        # Save routing map
        # torch.save(tta_module.routing_map, f"./results/analysis/{args.routing_strategy}_{args.set_id}_route_map.pt",)
        # Save Zero-shot results separately
        # if args.seed == 0:
        #     df.to_csv(f"./{args.results_dir}/{args.arch.replace('/', '')}_{args.set_id}_{args.tuner}_{args.seed}.csv", index=False)
    
    ##############################################
    # ---------------  Training  -----------------
    ##############################################    
    else:
        # run training over the dataset
        print("=> Training on trainset [{}]".format(set_id))

        # create dataset
        train_dataset = prepare_dataset(
            tta_module, 
            set_id, 
            args.num_views, 
            args.resolution, 
            args.dataset_mode, 
            split="train",
            few_shot=args.k_shot,
            seed=args.seed
        )
            
        # create dataloader
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True, 
            num_workers=args.workers, 
            pin_memory=True,
            drop_last=False
        )
        print("=> Number of train samples {} (# classes = {})".format(len(train_loader), len(train_dataset.classes)))

        # prepare the model for the current dataset
        # (set the class names and their embeddings for the current dataset)
        tta_module.prepare_for_training(set_id, train_dataset)

        # train
        trained_tta_module = train_adapt(train_loader, tta_module, args)
        del train_dataset, train_loader

        # test
        print("=> Evaluating on testset [{}]".format(set_id))
        # create dataset
        test_dataset = prepare_dataset(
            trained_tta_module,
            set_id, 
            args.num_views, 
            args.resolution, 
            args.dataset_mode,
            split="test"
        )

        # create dataloader
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1, # episodic TTA!
            shuffle=True, # irrelevant  
            num_workers=args.workers, 
            pin_memory=True,
            drop_last=False
        )
        print("=> Number of test samples {} (# classes = {})".format(len(test_loader), len(test_dataset.classes)))

        # prepare the model for the current dataset
        # (set the class names and their embeddings for the current dataset)
        trained_tta_module.prepare_for_training(set_id, test_dataset)
    
        # run evaluation over the dataset
        df, results[set_id] = test_time_adapt_eval(test_loader, trained_tta_module, args)
        # log and release memory
        accs = [results[set_id][k].item() for k in results[set_id] if "Acc@1" in k]
        balanced_accs = [results[set_id][k] for k in results[set_id] if "BalancedAcc" in k]
        print(f"=> Testset [{set_id}]: Acc@1 {accs[0]:.2f} BAcc@1 {balanced_accs[0]:.2f}\n") #/ Acc@5 {accs[1]:.2f} / Acc@10 {accs[2]:.2f}
        del test_dataset, test_loader


if __name__ == '__main__':
    import ttas as ttas
    parser = argparse.ArgumentParser(description='Test-Time Adaptation with Zero Temperature for Vision-Language Models.')

    # parameters for the TTA method
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_views', default=64, type=int, help='number of views for TTA')
    parser.add_argument('-t', '--tuner', type=str, default='ZeroShot', help='tuner to use', choices=ttas.__all__)
    parser.add_argument('--ctx_init', required=True, type=str, help="underscore separated context, such as 'a_photo_of_a' ")

    # model parameters
    parser.add_argument('-a', '--arch', metavar='ARCH', default='ViT-B/16')
    parser.add_argument('-m', '--model', type=str, default='clip', help='model to use: clip/vit', choices=['clip'])
    parser.add_argument('--templates', default=False, action="store_true", help="Use textual templates (+Ensemble in the paper).")
    parser.add_argument('--maple', default=False, action="store_true", help='Use MaPLe weights. Will load a different pretraining based on the seed.')
    parser.add_argument('--pretrained', type=str, default="openai", help="Pretrained Keyword for the OpenCLIP repo. \
                        Default: \"openai\", will also use OpenAI's implementation of CLIP.")
    
    # LoRA arguments
    parser.add_argument('--route', default=0, type=int, help='Routing among LoRA experts')
    parser.add_argument('--routing_strategy', default="uniform", type=str, help='Routing strategy among LoRA experts')
    parser.add_argument('--alpha', default=1, type=int, help='scaling (see LoRA paper)')
    parser.add_argument('--r', default=8, type=int, help='the rank of the low-rank matrices')
    parser.add_argument('--encoder', type=str, choices=['text', 'vision', 'both'], default='vision')
    parser.add_argument('--dropout_rate', default=0.5, type=float, help='dropout rate applied before the LoRA module')
    parser.add_argument('--params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA') 
    parser.add_argument('--position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'], help='where to put the LoRA modules')

    # Training arguments
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument("--eval", default=1, type=int, choices=[0, 1])
    parser.add_argument('--n_iters', default=500, type=int)
    parser.add_argument("--k_shot", default=None, type=int)
    parser.add_argument('--batch_size', default=32, type=int)

    # data parameters
    from data.datautils import ID_to_DIRNAME
    parser.add_argument('--resolution', default=224, type=int, help='CLIP image resolution')
    parser.add_argument('--dataset_mode', type=str, default='test', help='which split to use: train/val/test')
    parser.add_argument('--set_id', type=str, required=True, help='ID of the Test Dataset (case sensitive).', choices=list(ID_to_DIRNAME.keys()))

    # hardware arguments
    parser.add_argument('--gpu', default=0, type=int, help='GPU id to use.')
    parser.add_argument('--results_dir', type=str, default='./results/rough', help='directory to save results')
    parser.add_argument('-j', '--workers', default=6, type=int, metavar='N', help='number of data loading workers (default: 8)')

    # development arguments
    parser.add_argument('--debug_steps', type=int, default=-1)
    parser.add_argument('-p', '--print_freq', default=10, type=int, metavar='N', help='print frequency (default: 10)')
    
    args = parser.parse_args()
    
    # setup tensor cores 
    torch.set_float32_matmul_precision("medium")

    main(args)