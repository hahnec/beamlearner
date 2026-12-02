import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split
from torchinfo import summary
from pathlib import Path
from omegaconf import OmegaConf
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
import logging
import wandb
import time

from model.beamform import load_rf_and_params
from model.beamlearner import BeamLearner
from utils.phase_augment import PhaseShifter
from utils.phase_augment import RandomHorizontalLineShift, GeometricShift
from data.pala_dataset.pala_rf import PalaDatasetRf
from data.pala_dataset.utils.collate_fn_rf import collate_fn
from utils.transform import ArgsToTensor, NormalizeVol
from utils.gaussian2d_blur import gaussian2d_blur
from utils.nms import non_max_supp_torch
from utils.metrics import align_points, get_pala_error, localization_errors, pool_localization_errors
from utils.threshold import estimate_threshold
from utils.ulm_render import render_ulm_frame, tracks2img
from utils.srgb_conv import srgb_conv


normalize = lambda x: (x-x.min())/(x.max()-x.min()) if x.max()-x.min() > 0 else x-x.min()
img_color_map = lambda img, cmap: plt.get_cmap(cmap)(img)[..., :3]
truncate_outliers = lambda x, q=1e-4: np.where(x < np.quantile(x, q), np.quantile(x, q), np.where(x > np.quantile(x, 1-q), np.quantile(x, 1-q), x))
ulm_scale = lambda img, gamma: srgb_conv(normalize(truncate_outliers(img)**gamma))
ulm_align = lambda img, gamma, cmap: img_color_map(img=ulm_scale(img, gamma), cmap=cmap)
stretch_coords = lambda coords, scale: np.linspace(coords[0], coords[-1], int(len(coords) * scale), dtype=np.double)


if __name__ == '__main__':

    # load configuration
    cfg = OmegaConf.load('./config.yml')

    # override loaded configuration with CLI arguments
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    # for reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if cfg.logging:
        project = 'BF-ULM-' + ('TRAIN' if cfg.train else 'INFER')
        wb = wandb.init(project=project, resume='allow', anonymous='must')
        wb.config.update(OmegaConf.to_container(cfg, resolve=True))
    logging.info(f'Loading model {cfg.model_filename}')
    logging.info(f'Using device {cfg.device}')

    # dataset loading
    assert not (cfg.train and cfg.data_path.lower().__contains__('invivo')), 'Training on invivo data is not supported'
    transforms = [ArgsToTensor(), NormalizeVol()]
    dataset = PalaDatasetRf(
        dataset_path = cfg.data_dir,
        transforms = transforms,
        train = not cfg.data_path.lower().__contains__('invivo'),
        sequences = [0],
        rescale_factor = 1,
        upscale_factor = cfg.upscale_factor,
        transducer_interp = False,
        clutter_db = cfg.clutter_db if cfg.train else None,
        temporal_filter_opt = cfg.data_path.lower().__contains__('invivo'),
        pow_law_opt = cfg.pow_law_opt,
        skip_bmode = True,
    )
    if cfg.train and str(cfg.data_dir).lower().__contains__('insilico'):
        sequences = [15, 16, 17, 18, 19]
    elif str(cfg.data_dir).lower().__contains__('rat'):
        sequences = list(range(52))
    else:
        sequences = cfg.sequences

    # data-related configuration
    cfg.wavelength = float(dataset.get_key('wavelength'))
    cfg.origin_x = float(dataset.get_key('Origin')[0])
    cfg.origin_z = float(dataset.get_key('Origin')[2])
    cfg.nms_size = cfg.nms_size if cfg.nms_size else cfg.upscale_factor*2
    phase_shift = PhaseShifter(coords=dataset.get_key('param_z'), max_shift=cfg.max_shift)
    
    # data load configuration
    loader_args = dict(batch_size=cfg.batch_size, collate_fn=collate_fn, num_workers=min(4, os.cpu_count()), pin_memory=True)
    if cfg.train:
        # split into train and validation partitions
        n_val = int(len(dataset) * .15)
        n_train = len(dataset) - n_val
        train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(cfg.seed))

        # create data loaders
        loader_main = DataLoader(train_set, shuffle=True, **loader_args)
        loader_val = DataLoader(val_set, shuffle=False, drop_last=True, **loader_args)
        th_list = []
    else:
        # create data loader
        loader_main = DataLoader(dataset, shuffle=False, drop_last=True, **loader_args)

    y_acc, h_acc = None, None
    es_list, gt_list, er_list = [], [], []
    loc_lists = {'legacy': [], '1to1': []}
    x_coords = stretch_coords(dataset.get_key('param_x'), 1)
    z_coords = stretch_coords(dataset.get_key('param_z'), 1)

    # model settings
    model = BeamLearner(
        in_ch=2,
        tx_positions=dataset.get_key('xe'), 
        rx_sample_num=dataset.img_size[-2], 
        x_coords=x_coords, 
        z_coords=z_coords,
        fs=float(dataset.get_key('fs')), 
        t0=float(dataset.get_key('t0')), 
        f0=float(dataset.get_key('f0')), 
        c0=float(dataset.get_key('c')), 
        thetas=dataset.get_key('angles_list'),
        beta=1e-8,
        upscale_factor=cfg.upscale_factor,
        max_shift=cfg.max_shift,
        device=cfg.device,
        learn_phase=cfg.learn_phase,
        learn_apodization=cfg.learn_apodization,
        integrate=cfg.integrate,
        slice_type=cfg.slice_type,
        )

    if cfg.model_filename:
        state_dict = torch.load(str('./ckpts/'+cfg.model_filename), map_location=cfg.device)
        model.load_state_dict(state_dict)
    model.train() if cfg.train else model.eval()

    # training settings
    criterion = lambda x, y: torch.nn.functional.mse_loss(x, y)
    if cfg.train:
        optimizer = Adam(model.parameters(), lr=cfg.lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    step = 0
    for e in range(cfg.epochs if cfg.train else 1):
        epoch_loss = 0
        # iterate through sequences
        for s, sequence in enumerate(sequences):
            # load next sequence 
            dataset.read_sequence(sequence)
            loader_main = DataLoader(dataset, shuffle=cfg.train, **loader_args)
            with tqdm(total=len(loader_main), desc=f'Sequence {s}/{len(sequences)}', unit='img') as pbar:
                for i, batch in enumerate(loader_main):
                    
                    tic = time.process_time()

                    # retrieve and prepare data
                    iq = batch[0].swapaxes(-2, -1).to(cfg.device)
                    h_true = batch[3].swapaxes(-2, -1).to(cfg.device)
                    gt_pts = batch[4]
                    bmode_scales = (len(model.z_coords)/dataset.img_size[-2], 1)
                    h_true = F.interpolate(h_true, scale_factor=bmode_scales, mode='bicubic', antialias=True)
                    h_true[h_true<0] = 0
                    h_blur = gaussian2d_blur(h_true.float(), kernel_size=9, sigma=1)
                    if cfg.upscale_factor > 1:
                        y_blur = F.interpolate(h_blur, scale_factor=1/cfg.upscale_factor, mode='bicubic', antialias=True)
                        y_blur[y_blur<0] = 0
                    else:
                        y_blur = h_blur
                    h_true = h_true.mean(1)[:, None]
                    h_true /= h_true.max()
                    h_blur /= h_blur.max()
                    y_blur /= y_blur.max()

                    # augment phase aberration
                    x, p_true = phase_shift(iq) if cfg.phase_augment else (iq, torch.zeros_like(iq))

                    # inference
                    infer_start = time.process_time()
                    y, d, p, h = model(x)
                    infer_time = time.process_time() - infer_start

                    if cfg.train:
                        # loss
                        rf_loss = cfg.lambda_rf * criterion(d.squeeze(), iq) if cfg.phase_augment else 0
                        pe_loss = cfg.lambda_pe * criterion(p, p_true) if p is not None else 0
                        bf_loss = cfg.lambda_bf * criterion(y, y_blur)
                        loss = rf_loss + pe_loss + bf_loss
                        if cfg.upscale_factor > 1:
                            hr_loss = cfg.lambda_hr * (criterion(h, 50*h_blur) + 1e+0*torch.mean(h.abs()))
                            loss += hr_loss
                        epoch_loss += loss.item()
                        pbar.set_postfix(**{'loss (batch)': loss.item()})

                        # back-propagation
                        loss.backward()
                        optimizer.step()
                        optimizer.zero_grad()

                    step += 1
                    pbar.update(cfg.batch_size)

                    #mask2predict = np.stack([normalize(y_blur[0][0].detach().cpu().numpy()), normalize(y[0][0].detach().cpu().numpy()),normalize(y_blur[0][0].detach().cpu().numpy())], axis=-1)
                    #plt.imshow(mask2predict)

                    nms_start = time.process_time()
                    m = non_max_supp_torch(h, size=cfg.nms_size).detach()
                    th = cfg.nms_threshold if cfg.nms_threshold else m.mean()*2
                    m[m<th] = 0
                    nms_time = time.process_time() - nms_start
                    pts_start = time.process_time()
                    es_points, gt_points = align_points(m.swapaxes(-2, -1), gt_pts, cfg=cfg)
                    pts_time = time.process_time() - pts_start
                    frame_time = time.process_time() - tic

                    es_list.append(es_points[0])
                    gt_list.append(gt_points[0])
                    
                    y_np = y[0].sum(0).detach().cpu().numpy()
                    h_np = h[0].sum(0).detach().cpu().numpy()
                    h_np[h_np<0] = 0
                    y_np = normalize(truncate_outliers(y_np))
                    h_np = normalize(truncate_outliers(h_np))
                    y_acc = y_acc + y_np/dataset.frames_per_seq if y_acc is not None else y_np/dataset.frames_per_seq
                    h_acc = h_acc + h_np/dataset.frames_per_seq if h_acc is not None else h_np/dataset.frames_per_seq

                    if cfg.data_path.lower().__contains__('pala'):
                        # assessment via PALA metrics
                        result = get_pala_error(es_points, gt_points)[0]
                        er_list.append(result)
                        # true RMSE with legacy (nearest-neighbor) and one-to-one matching
                        for key, one_to_one in (('legacy', False), ('1to1', True)):
                            loc_lists[key].append(localization_errors(es_points[0][:2].T, gt_points[0][:2].T, one_to_one=one_to_one))

                        if cfg.logging:
                            wb.log({
                                'RMSE': result[0],
                                'Precision': result[1],
                                'Recall': result[2],
                                'Jaccard': result[3],
                                'TruePositive': result[4],
                                'FalsePositive': result[5],
                                'FalseNegative': result[6],
                                'FrameTime': frame_time,
                                'InferTime': infer_time,
                                'NMS_Time': nms_time,
                                'PointsTime': pts_time,
                                'TotalTime': infer_time+nms_time+pts_time,
                                'frame': int(i) + sequence * dataset.frames_per_seq,
                            })
                    if cfg.train:
                        th_roc = estimate_threshold(*((h_true[0].clone(), h[0].detach()) if cfg.upscale_factor > 1 else (y_blur[0], y[0].detach())))
                        th_list.append(th_roc)
                        if cfg.logging:
                            wb.log({
                                'epoch': e,
                                'step': step,
                                'total_loss': loss.item(),
                                'rf_loss': rf_loss,
                                'pe_loss': pe_loss,
                                'bf_loss': bf_loss,
                                'hr_loss': hr_loss if cfg.upscale_factor > 1 else 0,
                            })
            if cfg.logging:
                if e % 40 == 1:
                    widx = len(d[0])//2
                    wb.log({
                        'iq_estimate_real': wandb.Image(normalize(d[0][widx,0].detach().cpu().numpy())),
                        'iq_estimate_imag': wandb.Image(normalize(d[0][widx,1].detach().cpu().numpy())),
                        'iq_distort_real': wandb.Image(normalize(x[0][widx,0].detach().cpu().numpy())),
                        'iq_distort_imag': wandb.Image(normalize(x[0][widx,1].detach().cpu().numpy())),
                        'iq_truth_real': wandb.Image(normalize(iq[0][widx,0].detach().cpu().numpy())),
                        'iq_truth_imag': wandb.Image(normalize(iq[0][widx,1].detach().cpu().numpy())),
                        'bmode_est_real': wandb.Image(normalize(y[0][0].detach().cpu().numpy())),
                        'bmode_est_imag': wandb.Image(normalize(y[0][1].detach().cpu().numpy())),
                        'bmode_tru_real': wandb.Image(normalize(y_blur[0][0].detach().cpu().numpy())),
                        'bmode_tru_imag': wandb.Image(normalize(y_blur[0][1].detach().cpu().numpy())),
                    })
                    if cfg.learn_phase:
                        wb.log({
                            'phase_est_real': wandb.Image(normalize(p[0][widx,0].unsqueeze(-1).detach().cpu().numpy())),
                            'phase_tru_real': wandb.Image(normalize(p_true[0][widx,0].unsqueeze(-1).detach().cpu().numpy())),
                            'phase_est_imag': wandb.Image(normalize(p[0][widx,1].unsqueeze(-1).detach().cpu().numpy())),
                            'phase_tru_imag': wandb.Image(normalize(p_true[0][widx,1].unsqueeze(-1).detach().cpu().numpy())),
                        })
                    if cfg.upscale_factor > 1:
                        wb.log({
                            'hr_estimate': wandb.Image(normalize(h[0, 0].detach().cpu().numpy())),
                            'hr_truth': wandb.Image(normalize(h_blur[0, 0].detach().cpu().numpy())),
                        })

            # update learning rate after each epoch
            if cfg.train: scheduler.step()

    if cfg.logging and cfg.train:
        wandb.summary['total_loss'] = loss.item()
        wb.log({'ROC_threshold': np.mean(th_list)})
        wandb.finish()
        # checkpoint saving
        dir_checkpoint = Path('./ckpts/')
        dir_checkpoint.mkdir(parents=True, exist_ok=True)
        state_dict = model.state_dict()
        torch.save(state_dict, str(dir_checkpoint / (wb.name+str('_ckpt_epoch{}.pth'.format(e)))))
        logging.info(f'Checkpoint {e} saved!')
    elif cfg.logging and not cfg.train:
        
        try:
            # ULM frame
            scale = cfg.upscale_factor if cfg.upscale_factor > 10 else 10
            gtru_ulm_img, _ = tracks2img(gt_list, img_size=np.array(y.shape[-2:][::-1]), scale=scale, mode=cfg.tracking, fps=dataset.frames_per_seq) if np.vstack(gt_list).size > 0 else (np.zeros(np.array(y.shape[-2:][::-1])*scale), np.zeros(np.array(y.shape[-2:][::-1])*scale))
            sres_ulm_img, velo_ulm_img = render_ulm_frame(es_list, np.array(y.shape[-2:][::-1]), cfg, fps=dataset.frames_per_seq, scale=scale) if np.vstack(es_list).size > 0 else (np.zeros(np.array(y.shape[-2:][::-1])*scale), np.zeros(np.array(y.shape[-2:][::-1])*scale))
            ssim_score = ssim(gtru_ulm_img[:, 2*cfg.upscale_factor:-2*cfg.upscale_factor], sres_ulm_img[:, 2*cfg.upscale_factor:-2*cfg.upscale_factor], data_range=sres_ulm_img.max()-sres_ulm_img.min()) if str(cfg.data_dir).lower().__contains__('insilico') else float('nan')

            # gamma, sRGB gamma correction and color mapping
            cmap = 'hot' if str(cfg.data_dir).lower().__contains__('rat') else 'inferno'
            sres_ulm_map = ulm_align(sres_ulm_img, gamma=cfg.gamma, cmap=cmap)
            gtru_ulm_map = ulm_align(gtru_ulm_img, gamma=cfg.gamma, cmap=cmap)
            yacc_ulm_map = ulm_align(normalize(y_acc), gamma=cfg.gamma, cmap=cmap)
            hacc_ulm_map = ulm_align(normalize(h_acc), gamma=cfg.gamma, cmap=cmap)

            wandb.log({"sres_ulm_img": wandb.Image(sres_ulm_map)})
            wandb.log({"gtru_ulm_img": wandb.Image(gtru_ulm_map)})
            wandb.log({"yacc_ulm_img": wandb.Image(yacc_ulm_map)})
            wandb.log({"hacc_ulm_img": wandb.Image(hacc_ulm_map)})
        except BaseException as e:
            print(e)

        errs = torch.tensor(er_list)
        wandb.summary['TotalRMSE'] = torch.nanmean(errs[..., 0], axis=0) if cfg.data_dir.lower().__contains__('insilico') else float('nan')
        wandb.summary['TotalRMSEstd'] = torch.std(errs[..., 0][~torch.isnan(errs[..., 0])], axis=0) if cfg.data_dir.lower().__contains__('insilico') else float('nan')
        wandb.summary['TotalJaccard'] = torch.nanmean(errs[..., 3], axis=0) if cfg.data_dir.lower().__contains__('insilico') else float('nan')
        wandb.summary['SSIM'] = ssim_score if cfg.data_dir.lower().__contains__('insilico') else float('nan')
        if cfg.data_dir.lower().__contains__('insilico'):
            for key, results in loc_lists.items():
                pooled = pool_localization_errors(results)
                print(key, {name: round(float(value), 5) for name, value in pooled.items()})
                for name, value in pooled.items():
                    wandb.summary[key+'/'+name] = value
        wandb.summary['TotalParameters'] = int(str(summary(model)).split('\n')[-3].split(' ')[-1].replace(',',''))
        wandb.save(str(Path('.') / 'logged_errors.csv'))
        wandb.finish()
