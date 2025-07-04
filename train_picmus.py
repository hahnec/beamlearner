import torch
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import wandb
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf

from load_picmus import PicmusDataset
from model.beamlearner import BeamLearner
from utils.transform import NormalizeVol
import matplotlib.pyplot as plt

img_norm = lambda x: (x-x.min())/(x.max()-x.min())

def log_norm(x, eps=1e-10, vmin=-60.0, vmax=0.0):
    x_db = 20 * np.log10(np.abs(x) + eps)
    x_db -= x_db.max()
    x_db = np.clip(x_db, vmin, vmax)
    return x_db

if __name__ == '__main__':

    # load configuration
    cfg = OmegaConf.load('./config.yml')

    # override loaded configuration with CLI arguments
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    wb = None
    if cfg.logging:
        project = 'Picmus-' + ('TRAIN' if cfg.train else 'INFER')
        wb = wandb.init(project=project, resume='allow', anonymous='must')
        wb.config.update(OmegaConf.to_container(cfg, resolve=True))

    # for reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    root = './data/picmus/archive_to_download/database/'
    dataset = PicmusDataset(root, sim_opt=True, res_opt=True, scale_factor=cfg.upscale_factor, transforms=[lambda x: NormalizeVol()(x)])
    angle_list = dataset.param['angles_list']

    # split into train and validation partitions
    n_val = int(len(dataset) * 0.0)
    n_train = len(dataset) - n_val
    train_set, valid_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(cfg.seed))
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
    if n_val > 0: valid_loader = DataLoader(valid_set, batch_size=cfg.batch_size, shuffle=True)

    # model settings
    model = BeamLearner(
        tx_positions=dataset.get_tx_positions(),
        rx_sample_num=dataset.iq_data.shape[-2] // cfg.upscale_factor,
        t0=dataset.param['t0'],
        fs=dataset.param['fs'] / cfg.upscale_factor,
        f0=dataset.param['f0'],
        c0=dataset.param['c'],
        rx_fnumber=dataset.param['rx_fnumber'],
        thetas=[dataset.param['angles_list'][0]],
        beta=0,
        x_coords=dataset.get_xcoords(),
        z_coords=dataset.get_zcoords(),
        upscale_factor=cfg.upscale_factor,
        learn_phase=cfg.learn_phase,
        learn_apodization=cfg.learn_apodization,
        integrate=cfg.integrate,
    )
    model.to(cfg.device)

    # training settings
    if cfg.learn_phase or cfg.learn_apodization:
        criterion = lambda x, y: torch.nn.functional.mse_loss(x, y)
        optimizer = Adam(model.parameters(), lr=cfg.lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    train_step, val_step = 0, 0
    for e in range(cfg.epochs):
        model.train()
        with tqdm(total=len(train_loader), desc='Train angles', unit='img') as pbar:
            for idx, batch in enumerate(train_loader):

                # obtain data
                iq = batch[0].to(cfg.device)
                gt = batch[1].to(cfg.device)
                angles = batch[2].to(cfg.device)
                gh = batch[3].to(cfg.device)

                # model process
                y, s, p, h = model(iq.swapaxes(1, 2), thetas=angles)

                # back-propagation
                loss = criterion(y, gt) #* cfg.lambda_bf*100 + torch.mean(y.abs())
                if cfg.upscale_factor > 1: loss += criterion(h, gh)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                train_step += 1
                pbar.update(cfg.batch_size)

                if cfg.logging:
                    wb.log({
                        'train_loss': loss.item(),
                        'train_step': train_step,
                    })

        if n_val > 0:
            model.eval()
            with tqdm(total=len(valid_loader), desc='Validation angles', unit='img') as pbar:
                for idx, batch in enumerate(valid_loader):

                    # obtain data
                    iq = batch[0].to(cfg.device)
                    gt = batch[1].to(cfg.device)
                    angles = batch[2].to(cfg.device)
                    gh = batch[3].to(cfg.device)

                    # model process
                    with torch.no_grad():
                        y, s, p, h = model(iq.swapaxes(1, 2), thetas=angles)

                    # back-propagation
                    loss = criterion(y, gt)
                    if cfg.upscale_factor > 1: loss += criterion(h, gh)

                    val_step += 1
                    pbar.update(cfg.batch_size)

                    if cfg.logging:
                        wb.log({
                            'val_loss': loss.item(),
                            'val_step': val_step,
                        })

                    if cfg.logging and e == cfg.epochs-1 and idx == 0:
                        for i in range(cfg.batch_size):
                            wb.log({
                                'val_pred_img': wandb.Image(img_norm(log_norm(y[i, 0].detach().cpu().numpy()))),
                                'val_truth_img': wandb.Image(img_norm(log_norm(gt[i, 0].cpu().numpy()))),
                                'val_step': val_step+i,
                            })                    

        if cfg.logging:
            wb.log({
                'lr': scheduler.get_last_lr()[-1],
                'epoch': e,
            })
        scheduler.step()

    # checkpoint saving
    if cfg.epochs > 0:
        dir_checkpoint = Path('./ckpts/')
        dir_checkpoint.mkdir(parents=True, exist_ok=True)
        state_dict = model.state_dict()
        torch.save(state_dict, str(dir_checkpoint / (wb.name+str('_ckpt_epoch{}.pt'.format(e)))))

    # test inference
    test_set = PicmusDataset(root, sim_opt=False, res_opt=True, scale_factor=cfg.upscale_factor, transforms=[lambda x: NormalizeVol()(x)])
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    from test_picmus import test_picmus
    test_picmus(model, test_loader, cfg, wb)

    if cfg.logging:
        wandb.finish()
