"""Run the released BAD-Gaussians trainer on the prepared local ETH3D frames."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from bad_gaussians.bad_config_method import bad_gaussians
from .prepare import DATASET, OUT


def build_config(data, run_name, iterations, downscales, views):
    config = deepcopy(bad_gaussians.config)
    config.data = data.resolve(strict=True)
    config.pipeline.datamanager.data = config.data
    config.pipeline.datamanager.dataparser.eval_mode = 'all'
    config.pipeline.datamanager.dataparser.downscale_factor = 1
    config.pipeline.model.num_downscales = downscales
    if downscales:
        config.pipeline.model.resolution_schedule = 3000
    if views is not None:
        config.pipeline.model.camera_optimizer.num_virtual_views = views
    config.vis = 'tensorboard'
    config.output_dir = (OUT/'training').resolve()
    config.experiment_name = run_name
    config.timestamp = 'eth3d-local'
    config.max_num_iterations = iterations
    config.steps_per_save = 2000
    config.steps_per_eval_batch = 1_000_000
    config.steps_per_eval_image = 1_000_000
    config.steps_per_eval_all_images = 1_000_000
    return config


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('--data',type=Path,default=DATASET)
    cli.add_argument('--iterations',type=int,default=30001)
    cli.add_argument('--downscales',type=int,default=0)
    cli.add_argument('--views',type=int)
    args = cli.parse_args()
    if args.iterations < 1 or args.downscales < 0 or (args.views is not None and args.views < 2):
        cli.error('Expected positive iteration count, non-negative downscales, and at least two shutter samples')
    cfg = build_config(args.data,args.name,args.iterations,args.downscales,args.views)
    run = cfg.get_base_dir()
    if run.exists():
        raise FileExistsError(run)
    random.seed(cfg.machine.seed)
    np.random.seed(cfg.machine.seed)
    torch.manual_seed(cfg.machine.seed)
    torch.set_num_threads(4)
    cfg.save_config()
    (run/'trainer.pid').write_text(f'{os.getpid()}\n')
    trainer = cfg.setup(local_rank=0,world_size=1)
    start = perf_counter()
    trainer.setup()
    print(f'TRAIN_READY {len(trainer.pipeline.datamanager.train_dataset)} images {run}',flush=True)
    trainer.train()
    result = {'steps':cfg.max_num_iterations,'elapsed_seconds':perf_counter()-start,
              'training_views':len(trainer.pipeline.datamanager.train_dataset),
              'gaussians':int(trainer.pipeline.model.num_points), 'device':torch.cuda.get_device_name(0)}
    (run/'local-completion.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main()
