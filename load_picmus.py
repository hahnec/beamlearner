import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
from pathlib import Path


class PicmusDataset(Dataset):
    def __init__(self, root, sim_opt=True, res_opt=False, transforms=[]):
        self.root = Path(root)
        self.sim_opt = sim_opt
        self.res_opt = res_opt
        self.transforms = transforms

        self.param = {}
        self._resolve_paths()
        self._load_data()

    def _resolve_paths(self):
        if self.sim_opt:
            if self.res_opt:
                self.path = 'simulation/resolution_distorsion/'
                self.name = 'resolution_distorsion_simu_dataset_iq.hdf5'
            else:
                self.path = 'simulation/contrast_speckle/'
                self.name = 'contrast_speckle_simu_dataset_iq.hdf5'
        else:
            if self.res_opt:
                self.path = 'experiments/resolution_distorsion/'
                self.name = 'resolution_distorsion_expe_dataset_iq.hdf5'
            else:
                self.path = 'experiments/contrast_speckle/'
                self.name = 'contrast_speckle_expe_dataset_iq.hdf5'

        self.dataset_path = self.root / self.path / self.name
        self.img_from_iq_path = self.root.parent / 'reconstructed_image' / self.path / self.name.replace('dataset_iq', 'img_from_iq')
        self.phantom_path = self.root / self.path / self.name.replace('dataset_iq.hdf5', 'phantom.hdf5')
        self.scan_path = self.root / self.path / self.name.replace('dataset_iq.hdf5', 'scan.hdf5')

    def _load_data(self):
        # Load IQ-reconstructed image
        with h5py.File(self.img_from_iq_path, 'r') as f:
            arr = next(iter(f['US'].values()))
            data_real = arr['data']['real'][()]
            data_imag = arr['data']['imag'][()]
            self.img_data = np.stack([data_real, data_imag], axis=0).astype(np.float32)
            self.img_data = self.img_data.swapaxes(-2, -1)

            self.waves_num = np.array(arr['number_plane_waves'])
            self.param['rx_fnumber'] = float(np.array(arr['receive_f_number']))
            self.param['tx_fnumber'] = float(np.array(arr['transmit_f_number']))
            self.param['tx_apodization'] = np.array(arr['transmit_apodization_window'])

        # Load raw IQ RF data
        with h5py.File(self.dataset_path, 'r') as f:
            arr = next(iter(f['US'].values()))
            rf_real = arr['data']['real'][()]
            rf_imag = arr['data']['imag'][()]
            self.rf_data = np.stack([rf_real, rf_imag], axis=0).astype(np.float32)
            self.rf_data = self.rf_data.swapaxes(-2, -1)

            self.param['fs'] = float(arr['sampling_frequency'][()])
            self.param['f0'] = float(arr['modulation_frequency'][()])
            self.param['t0'] = float(arr['initial_time'][()])
            self.param['xe'] = np.asarray(arr['probe_geometry'][()][0])
            self.param['c'] = float(arr['sound_speed'][()])
            self.param['angles_list'] = list(arr['angles'])

        # Load scan grid
        with h5py.File(self.scan_path, 'r') as f:
            arr = next(iter(f['US'].values()))
            self.param['param_x'] = np.asarray(arr['x_axis'], dtype=float)
            self.param['param_z'] = np.asarray(arr['z_axis'], dtype=float)

        # Load phantom (optional use)
        with h5py.File(self.phantom_path, 'r') as f:
            _ = next(iter(f['US'].values()))  # Placeholder: not used in this Dataset

    def __len__(self):
        return len(self.param['angles_list'])

    def __getitem__(self, idx):

        x = self.rf_data[:, idx][:, None]
        g = self.img_data.mean(1)

        for t in self.transforms:
            x = t(x)
            g = t(g)

        return torch.from_numpy(x), torch.from_numpy(g), self.param['angles_list'][idx]

if __name__ == '__main__':

    root = './data/picmus/archive_to_download/database/'
    dataset = PicmusDataset(root, sim_opt=True, res_opt=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    for batch in dataloader:
        iq = batch[0]     # [B, 2, 1, H, W]
        img = batch[1]   # [B, 2, 1, H, W]
        angle = round(float(batch[2]), 3)
        print(angle)