import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import wandb
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf

from load_picmus import PicmusDataset
from model.beamlearner import BeamLearner
from utils.transform import NormalizeVol
from train_picmus import img_norm, log_norm


def test_picmus(model, test_loader, cfg, wb):

    criterion = lambda x, y: torch.nn.functional.mse_loss(x, y)

    model.eval()
    test_step = 0
    y_angles, h_angles = [], []
    with tqdm(total=len(test_loader), desc='Test angles', unit='img') as pbar:
        for idx, batch in enumerate(test_loader):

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

            test_step += 1
            pbar.update(cfg.batch_size)

            if cfg.logging:
                wb.log({
                    'test_loss': loss.item(),
                    'test_step': test_step,
                })

            y_angles.append(y)
            h_angles.append(h)

    # fuse angles
    yc = torch.mean(torch.cat(y_angles), dim=0)
    hc = torch.mean(torch.cat(h_angles), dim=0) if cfg.upscale_factor > 1 else torch.zeros_like(yc)

    if cfg.logging:
        wb.log({
            'test_ypred_img': wandb.Image(img_norm(log_norm(yc[0].detach().cpu().numpy()))),
            'test_hpred_img': wandb.Image(img_norm(log_norm(hc[0].detach().cpu().numpy()))),
            'test_ytruth_img': wandb.Image(img_norm(log_norm(gt[0, 0].cpu().numpy()))),
            'test_htruth_img': wandb.Image(img_norm(log_norm(gh[0, 0].cpu().numpy()))),
            'test_step': test_step,
        })

    return yc, hc, gt, gh


if __name__ == '__main__':

    # load configuration
    cfg = OmegaConf.load('./config.yml')

    # override loaded configuration with CLI arguments
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    wb = None
    if cfg.logging:
        project = 'Picmus-INFER'
        wb = wandb.init(project=project, resume='allow', anonymous='must')
        wb.config.update(OmegaConf.to_container(cfg, resolve=True))

    # for reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    root = './data/picmus/archive_to_download/database/'
    dataset = PicmusDataset(root, sim_opt=False, res_opt=True, scale_factor=cfg.upscale_factor, transforms=[lambda x: NormalizeVol()(x)])
    angle_list = dataset.param['angles_list']
    test_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False)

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
    )
    model.to(cfg.device)

    # checkpoint loading
    if cfg.model_filename is not None:
        ckpt_paths = [fn for fn in Path('./ckpts').iterdir() if fn.name.startswith(cfg.model_filename.split('.')[0])]
        state_dict = torch.load(str(ckpt_paths[0]), map_location=cfg.device)
        model.load_state_dict(state_dict)
        logging.info(f'Model loaded from {cfg.model_filename}')

    yc, hc, gt, gh = test_picmus(model, test_loader, cfg, wb)

    if cfg.logging:
        wandb.finish()
