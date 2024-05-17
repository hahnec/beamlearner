import torch
import numpy as np
import h5py
from pathlib import Path

from model.beamform import load_rf_and_params
from model.beamlearner import BeamLearner
from utils.transform import NormalizeVol

model_filename = 'silver-dew-160_ckpt_epoch39.pth' #'terrifying-gargoyle-133_ckpt_epoch59.pth'#'ghastly-crypt-130_ckpt_epoch59.pth' #'single_ckpt'#'twilight-dragon-66_ckpt_epoch19'
device = 'cpu'

sim_opt = True
res_opt = True

root = '/home/chris/CodeProjects/16_multimodal_emg/data/archive_to_download/database/'
if sim_opt:
    if res_opt:
        path = 'simulation/resolution_distorsion/'
        name = 'resolution_distorsion_simu_dataset_iq.hdf5'
    else:
        path = 'simulation/contrast_speckle/'
        name = 'contrast_speckle_simu_dataset_iq.hdf5'
else:
    if res_opt:
        path = 'experiments/resolution_distorsion/'
        name = 'resolution_distorsion_expe_dataset_iq.hdf5'
    else:
        path = 'experiments/contrast_speckle/'
        name = 'contrast_speckle_expe_dataset_iq.hdf5'

param = {}

with h5py.File(str(Path(root).parent / 'reconstructed_image' / path / name.replace('dataset_iq', 'img_from_iq_orig')), 'r') as f:

    # Get the data
    dataset = f['US']
    key2 = list(f['US'])
    arr = f['US'][key2[0]]
    result_keys = arr.keys()

    g = np.array([arr['data']['real'][()], arr['data']['imag'][()]], dtype=np.float32).swapaxes(-2, -1)
    waves_num = np.array(arr['number_plane_waves'])
    rx_fnumber = float(np.array(arr['receive_f_number']))
    tx_fnumber = float(np.array(arr['transmit_f_number']))
    tx_apodization = np.array(arr['transmit_apodization_window'])

with h5py.File(str(root+path+name.replace('dataset_iq.hdf5', 'phantom.hdf5')), 'r') as f:

    # Get the data
    key2 = list(f['US'])
    arr = f['US'][key2[0]]

with h5py.File(str(root+path+name), 'r') as f:

    # Get the data
    key2 = list(f['US'])
    arr = f['US'][key2[0]]

    rf = np.array([arr['data']['real'][()], arr['data']['imag'][()]], dtype=np.float32).swapaxes(-2, -1)
    param['fs'] = float(arr['sampling_frequency'][()])
    param['f0'] = float(arr['modulation_frequency'][()])    #param['fs']/5 #
    param['t0'] = float(arr['initial_time'][()])
    param['xe'] = np.asarray(arr['probe_geometry'][()][0])
    param['c'] = float(arr['sound_speed'][()])
    param['angles_list'] = list(arr['angles'])

with h5py.File(str(root+path+name.replace('dataset_iq.hdf5', 'scan.hdf5')), 'r') as f:

    # Get the data
    key2 = list(f['US'])
    arr = f['US'][key2[0]]
    param['param_x'] = np.asarray(f['US'][key2[0]]['x_axis'], dtype=float)
    param['param_z'] = np.asarray(f['US'][key2[0]]['z_axis'], dtype=float)


x = torch.tensor(rf[None, ...]).float().permute(0,2,1,3,4)
x = x.to(device)
x = x[:, 37][:, None]
param['angles_list'] = [param['angles_list'][37]]
div = 1#1.49#25

# interpolation in an attempt to close domain gap
if False:
    sample_ratio = 15625000 / 5208000
    param['fs'] = 15625000
    param['f0'] = 5208000

# normalize amplitude data
normalize = NormalizeVol()
x, _ = normalize(x, torch.zeros_like(x))

with torch.no_grad():
    model = BeamLearner(
        tx_positions=torch.tensor(param['xe']).clone().detach(),
        rx_sample_num=int(rf.shape[-2]//div),#len(param['param_z']),#
        t0=param['t0'],
        fs=param['fs'],
        f0=param['f0'],
        c0=param['c'],
        rx_fnumber=rx_fnumber,
        thetas=param['angles_list'],
        x_coords=param['param_x'],
        z_coords=param['param_z'],
        upscale_factor=8,
        learn_phase=False,
        learn_apodization=True if model_filename else False,
        )

    model.to(device=device)
    if model_filename:
        state_dict = torch.load(str('./ckpts/'+model_filename), map_location=device)
        model.load_state_dict(state_dict)
    model.eval()

    #model.zero_weights_init(model.phase_feature_extractor)

    y, s, p, h = model(x[..., :int(rf.shape[-2]//div), :])

    # Rescale
    #y = 20 * torch.log10(y)#.clamp(min=1e-10))

    # Remove infs and NaNs
    #y[torch.isnan(y) | torch.isinf(y)] = torch.min(y[torch.isfinite(y)])

    # Normalize
    #y -= y.max()

# merge transmit angles
#p = p.mean(1)

import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3)
axs[0].imshow(g[0][0].squeeze(), vmin=g[0][0].min(), vmax=g[0][0].max(), cmap='gray')
axs[1].imshow(y[0][0].T.detach().cpu().numpy().squeeze(), vmin=y[0][0].min(), vmax=y[0][0].max(), cmap='gray')
axs[2].imshow(h[0][0].T.detach().cpu().numpy().squeeze(), vmin=h[0][0].min(), vmax=h[0][0].max(), cmap='gray')
axs[0].set_title('reference')
axs[1].set_title('lo-res output')
axs[2].set_title('hi-res output')
plt.show()

with h5py.File(str(Path(root).parent / 'reconstructed_image' / path / name.replace('dataset_iq', 'img_from_iq')), "a") as f:
    f['US/US_DATASET0000/data/real'][0] = y[0, 0].float().numpy().astype('float32')
    f['US/US_DATASET0000/data/imag'][0] = np.zeros_like(y[0, 1].float().numpy().astype('float32'))
    #dset = f.create_dataset('US/US_DATASET0000/number_plane_waves', data=waves_num[0], dtype='f')
    #dset = f.create_dataset('US/US_DATASET0000/receive_f_number', data=rx_fnumber, dtype='f')
    #dset = f.create_dataset('US/US_DATASET0000/transmit_f_number', data=tx_fnumber, dtype='f')

# load saved file for testing purposes
with h5py.File(str(Path(root).parent / 'reconstructed_image' / path / name.replace('dataset_iq', 'img_from_iq')), "r") as f:
    # Get the data
    key2 = list(f['US'])
    arr = f['US'][key2[0]]
    result_keys = list(arr['data'].keys())
    g = np.array([arr['data']['real'][()], arr['data']['imag'][()]], dtype=np.float32).swapaxes(-2, -1)
