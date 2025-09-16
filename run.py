import os
import wandb
import torch
import argparse
import torch.utils.data
import torch.backends.cudnn as cudnn

from ttas import get_tta_module
from data import prepare_dataset
from utils.tools import (display_results, print, seed_everything)
from utils.run_utils import (router, create_results_filename, augment_results, train_adapt, test_time_adapt_eval)

class BestModelTracker:
    def __init__(self):
        self.best_bacc = 0.0
        self.best_model = None
        self.best_args = None

TRACKER = BestModelTracker()

def sweep_main():
    import yaml
    parser = argparse.ArgumentParser(description='Test-Time Adaptation with Zero Temperature for Vision-Language Models (Sweep Mode).')
    parser.add_argument('--config', type=str, default='scripts/sweep.yml', help='Path to sweep config YAML.')
    parser.add_argument('--defaults', type=str, default='scripts/default.yml', help='Path to default values YAML.')
    args, unknown = parser.parse_known_args()

    # Load sweep config
    with open(args.config, 'r') as file:
        sweep_configuration = yaml.safe_load(file)

    # Load default values
    with open(args.defaults, 'r') as file:
        default_config = yaml.safe_load(file)

    # Set sweep defaults
    sweep_configuration['parameters'] = sweep_configuration.get('parameters', {})
    for k, v in default_config.items():
        if k not in sweep_configuration['parameters']:
            sweep_configuration['parameters'][k] = {'value': v}

    # Initialize sweep
    # Create project name using the dataset ID
    project_name = f"{default_config['set_id'].upper()}_LoRA_Train"
    sweep_id = wandb.sweep(sweep=sweep_configuration, project=project_name)

    def wandb_run():
        with wandb.init(project=project_name) as run:
            # Start with default configuration
            config = default_config.copy()
            
            # Update config with sweep parameters
            config.update(dict(run.config))
            
            # Convert config to Namespace
            sweep_args = argparse.Namespace(**config)
            
            # Add experiment name based on parameters
            run.name = f"r{sweep_args.r}_dr{sweep_args.dropout_rate}_pos{sweep_args.position}_params{''.join(sweep_args.params)}"
            
            # Run main and get results
            with torch.cuda.device(sweep_args.gpu):
                main(sweep_args)

    # Run sweep with 1 agent
    wandb.agent(sweep_id, function=wandb_run)   

def main(args):

    # reproducibility
    seed_everything(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True) # warn_only needed to allow for torch.topk
    cudnn.benchmark = True

    # reset the class variables
    from loralib.layers import PlainMultiheadAttentionLoRA
    PlainMultiheadAttentionLoRA.reset_logits()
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
    
    ################################################
    # --------------  Evalution  ----------------- #
    ################################################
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
        _, results[set_id] = test_time_adapt_eval(test_loader, tta_module, args)
        # log and release memory
        accs = [results[set_id][k].item() for k in results[set_id] if "Acc@1" in k]
        balanced_accs = [results[set_id][k] for k in results[set_id] if "BalancedAcc" in k]
        print(f"=> Testset [{set_id}]: Acc@1 {accs[0]:.2f} BAcc@1 {balanced_accs[0]:.2f}\n")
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
    
    ################################################
    # ---------------  Training  ----------------- #
    ################################################   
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
        print("=> Number of train samples {} (# classes = {})".format(train_dataset.info["splits_num_samples"][train_dataset.split], 
                                                                      len(train_dataset.classes)))

        # prepare the model for the current dataset
        # (set the class names and their embeddings for the current dataset)
        tta_module.prepare_for_training(set_id, train_dataset)

        # train
        trained_tta_module, acc, bacc, loss = train_adapt(train_loader, tta_module, args)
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
        print("=> Number of test samples {} (# classes = {})".format(test_dataset.info["splits_num_samples"][test_dataset.split], 
                                                                     len(test_dataset.classes)))

        # prepare the model for the current dataset
        # (set the class names and their embeddings for the current dataset)
        trained_tta_module.prepare_for_training(set_id, test_dataset)

        # run evaluation over the dataset
        df, results[set_id] = test_time_adapt_eval(test_loader, trained_tta_module, args)
        # log and release memory
        accs = [results[set_id][k].item() for k in results[set_id] if "Acc@1" in k]
        balanced_accs = [results[set_id][k] for k in results[set_id] if "BalancedAcc" in k]
        print(f"=> Testset [{set_id}]: Acc@1 {accs[0]:.2f} BAcc@1 {balanced_accs[0]:.2f}\n")
        del test_dataset, test_loader

    if '--sweep' in sys.argv:
        # Log metrics and parameters for this run
        run_metrics = {
            "Training Acc": acc,
            "Training Balanced Acc": bacc,
            "Training Loss": loss,
            "Testing Acc": accs[0],
            "Testing Balanced Acc": balanced_accs[0],
            # Add hyperparameters for tracking
            "lr": args.lr,
            "batch_size": args.batch_size,
            "lambda_val": args.lambda_val,
            "rank": args.r,
            "n_iters": args.n_iters,
            "dropout_rate": args.dropout_rate,
            "alpha": args.alpha,
            "position": args.position,
            "params": "_".join(args.params) if isinstance(args.params, (list, tuple)) else args.params
        }
        
        # Add all balanced accuracy metrics from test results
        test_bacc = None
        for key in results[args.set_id]:
            if "BalancedAcc" in key:
                run_metrics[f"Test_{key}"] = results[args.set_id][key]
                if key == "BalancedAcc[%]":  # Use this as our tracking metric
                    test_bacc = results[args.set_id][key]
        
        # Track best model based on balanced accuracy
        if test_bacc is not None and test_bacc > TRACKER.best_bacc:
            print(f"==>Saving the LoRA model with balanced acc: {test_bacc:.4f} better than: {TRACKER.best_bacc:.4f}")
            TRACKER.best_bacc = test_bacc
            TRACKER.best_model = trained_tta_module
            TRACKER.best_args = args
            # Save LoRA parameters for the best model
            from loralib.utils import save_lora
            save_lora(args, trained_tta_module.list_lora_layers)
            
            # Log best model metrics
            run_metrics['best_model'] = True
            run_metrics['best_balanced_acc'] = test_bacc
        else:
            run_metrics['best_model'] = False
            run_metrics['best_balanced_acc'] = TRACKER.best_bacc
        
        wandb.log(run_metrics)
    else:
        if not args.eval:
            # Save LoRA parameters for the best model
            from loralib.utils import save_lora
            save_lora(args, trained_tta_module.list_lora_layers)

        print("===DONE===")


if __name__ == '__main__':
    import sys
    if '--sweep' in sys.argv:
        sweep_main()
    else:
        import ttas as ttas
        parser = argparse.ArgumentParser(description='Test-Time Adaptation with Zero Temperature for Vision-Language Models.')

        # parameters for the TTA method
        parser.add_argument('--seed', type=int, default=0)
        parser.add_argument('--num_views', default=1, type=int, help='number of views for TTA')
        parser.add_argument('-t', '--tuner', type=str, default='ZeroShot', help='tuner to use', choices=ttas.__all__)
        parser.add_argument('--ctx_init', required=True, type=str, help="underscore separated context, such as 'a_photo_of_a' ")

        # model parameters
        parser.add_argument('-a', '--arch', metavar='ARCH', default='ViT-B/16')
        parser.add_argument('-m', '--model', type=str, default='clip', help='model to use: clip/vit', choices=['clip'])
        parser.add_argument('--templates', default=False, action="store_true", help="Use textual templates (+Ensemble in the paper).")
        parser.add_argument('--maple', default=False, action="store_true", help='Use MaPLe weights. Will load a different pretraining based on the seed.')
        parser.add_argument('--pretrained', type=str, default="openai", help="Pretrained Keyword for the OpenCLIP repo. \n                        Default: \"openai\", will also use OpenAI's implementation of CLIP.")

        # LoRA arguments
        parser.add_argument('--route', default=0, type=int, help='Routing among LoRA experts')
        parser.add_argument('--routing_strategy', default="uniform", type=str, help='Routing strategy among LoRA experts')
        parser.add_argument('--alpha', default=1, type=int, help='scaling (see LoRA paper)')
        parser.add_argument('--r', default=8, type=int, help='the rank of the low-rank matrices')
        parser.add_argument('--encoder', type=str, choices=['text', 'vision', 'both'], default='vision')
        parser.add_argument('--dropout_rate', default=0.25, type=float, help='dropout rate applied before the LoRA module')
        parser.add_argument('--params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA') 
        parser.add_argument('--position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'], help='where to put the LoRA modules')

        # Training arguments
        parser.add_argument('--lr', default=2e-4, type=float)
        parser.add_argument("--eval", default=1, type=int, choices=[0, 1])
        parser.add_argument('--n_iters', default=500, type=int)
        parser.add_argument('--batch_size', default=32, type=int)
        parser.add_argument('--lambda_val', default=1, type=float)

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


        main(args)