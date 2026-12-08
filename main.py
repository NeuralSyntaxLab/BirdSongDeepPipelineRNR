"""
Execution entry point for the Birdsong Training Pipeline.
"""

__author__ = "Houtan Ghaffari"
__email__ = "houtan.ghaffari@gmail.com"
__version__ = "1.0.0"

from config import get_task_config
from engine import seed_everything

def main() -> None:
    seed_everything()
    args = get_task_config()

    if args.task in ['ssl_mae', 'ssl_osc', 'cosface']:
        from engine.run_logging import setup_run, save_config, log_environment, get_logger
        run_dir = setup_run(args)
        log_environment(args)
        if args.task == 'cosface':
            import json
            from pathlib import Path
            if args.manifest_path:  # an existing segments.csv, with classes.json next to it
                args.custom_df_path = args.manifest_path
                classes = json.load(open(Path(args.manifest_path).parent / 'classes.json'))
                args.num_classes = len(classes) + 1
            else:
                from cosface_manifest import build_labeled_manifest
                info = build_labeled_manifest(args.dataset, run_dir, log=get_logger().info)
                args.custom_df_path, args.num_classes = info['segments'], info['num_classes']
        elif args.manifest_path:
            args.custom_df_path = args.manifest_path
        elif args.dataset:
            from ssl_manifest import build_ssl_manifest
            args.custom_df_path = str(run_dir / 'manifest.csv')
            build_ssl_manifest(args.dataset, args.custom_df_path, log=get_logger().info)
        save_config(args)

    # Route to the correct training pipeline based on the task
    if args.task == 'ssl_mae':
        from engine.ssl_trainer import run_ssl_mae
        run_ssl_mae(args)

    elif args.task == 'ssl_osc':
        from engine.ssl_trainer import run_ssl_osc
        run_ssl_osc(args)

    elif args.task == 'cosface':
        from engine.cosface_trainer import run_cosface
        run_cosface(args)

    elif args.task == 'supervised':
        from engine.trainer import run_supervised_experiment
        run_supervised_experiment(args)

    elif args.task == 'semi-supervised':
        from engine.semisl_trainer import run_semisupervised_experiment
        run_semisupervised_experiment(args)

    else:
        raise ValueError(f"Unknown task configuration: {args.task}")

if __name__ == '__main__':
    main()