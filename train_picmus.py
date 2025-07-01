import torch
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf

from data.load_picmus_angle import PicmusDataset
from model.beamlearner import BeamLearner
from model.fspcn import fSPCN
from utils.transform import NormalizeVol

if __name__ == '__main__':

    # load configuration
    cfg = OmegaConf.load('./config.yml')

    # override loaded configuration with CLI arguments
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    # for reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    root = './data/picmus/archive_to_download/database/'
    dataset = PicmusDataset(root, sim_opt=True, res_opt=False)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)
    angle_list = dataset.param['angles_list']

    # model settings
    model = BeamLearner(
        tx_positions=torch.tensor(dataset.param['xe']).clone().detach(),
        rx_sample_num=473,
        t0=dataset.param['t0'],
        fs=dataset.param['fs'],
        f0=dataset.param['f0'],
        c0=dataset.param['c'],
        rx_fnumber=dataset.param['rx_fnumber'],
        thetas=[dataset.param['angles_list'][0]],
        beta=1,
        x_coords=dataset.param['param_x'],
        z_coords=dataset.param['param_z'],
        upscale_factor=1,
        learn_phase=False,
        learn_apodization=True,
        feature_extractor=fSPCN,
    )
    model.to(cfg.device)
    model.train()

    # training settings
    optimizer = Adam(model.parameters(), lr=cfg.lr)
    criterion = lambda x, y: torch.nn.functional.mse_loss(x, y)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    step = 0
    for e in range(cfg.epochs):
        with tqdm(total=len(angle_list), desc='Processing angles', unit='img') as pbar:
            for idx, batch in enumerate(dataloader):

                # obtain data
                iq = batch[0].to(cfg.device)
                gt = batch[1].mean(2).moveaxis(-2, -1).to(cfg.device)
                angles = batch[2].to(cfg.device)

                # model process
                model.thetas = angles
                y, s, p, h = model(iq.swapaxes(1, 2))

                # back-propagation
                loss = criterion(y, gt)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                step += 1
                pbar.update(cfg.batch_size)

    # checkpoint saving
    dir_checkpoint = Path('./ckpts/')
    dir_checkpoint.mkdir(parents=True, exist_ok=True)
    state_dict = model.state_dict()
    torch.save(state_dict, str(dir_checkpoint / str('picmus_ckpt_epoch{}.pth'.format(e))))