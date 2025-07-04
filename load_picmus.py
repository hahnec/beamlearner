import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import h5py
import numpy as np
from pathlib import Path


def safe_downsample(iq_data_np: np.ndarray, factor: int):
    """
    Downsamples complex IQ data safely with antialiasing.

    Args:
        iq_data_np: np.ndarray of shape (2, 1, H, W), float32
        factor: int, spatial downscaling factor (must divide H and W)

    Returns:
        torch.Tensor: downsampled IQ data of shape (2, 1, H', W'), float32
    """
    iq_tensor = torch.from_numpy(iq_data_np)  # (2, 1, H, W)
    C, B, H, W = iq_tensor.shape
    new_H, new_W = H // factor, W // factor

    # Downsample real and imaginary parts independently
    downsampled = F.interpolate(iq_tensor, size=(new_H, new_W), mode='bilinear', align_corners=False, antialias=True)
    return downsampled.numpy()


class PicmusDataset(Dataset):
    def __init__(self, root, sim_opt=True, res_opt=False, scale_factor=1, transforms=[]):
        self.root = Path(root)
        self.sim_opt = sim_opt
        self.res_opt = res_opt
        self.scale_factor = scale_factor
        self.transforms = transforms

        self.param = {}
        self._resolve_paths()
        self._load_data()
        #self._transform_all()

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

    def _transform_all(self):

        for t in self.transforms:
            self.img_data = t(self.img_data)
            self.iq_data = t(self.iq_data)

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
            self.iq_data = np.stack([rf_real, rf_imag], axis=0).astype(np.float32)
            self.iq_data = self.iq_data.swapaxes(-2, -1)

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

    def get_tx_positions(self):
        return self.resample(self.param['xe'])

    def get_xcoords(self):
        return self.resample(self.param['param_x'])

    def get_zcoords(self):
        return self.resample(self.param['param_z'])

    def resample(self, coords):
        
        new_coords = coords
        if self.scale_factor > 1:
            x_min, x_max = coords[0], coords[-1]
            new_num_positions = len(coords) // self.scale_factor
            new_coords = np.linspace(x_min, x_max, new_num_positions, dtype=np.float32)

        return new_coords

    def __len__(self):
        return len(self.param['angles_list'])

    def __getitem__(self, idx):

        angle = self.param['angles_list'][idx]
        x = self.iq_data[:, idx][:, None]
        g = self.img_data.mean(1, keepdims=True)

        gh = g
        if self.scale_factor > 1:
            # downscale
            x = safe_downsample(x, factor=self.scale_factor)
            g = safe_downsample(g, factor=self.scale_factor)
            # resize high resolution frame to multiple of downscaled version
            new_H, new_W = len(self.get_zcoords()) * self.scale_factor, len(self.get_xcoords()) * self.scale_factor
            gh = F.interpolate(torch.from_numpy(gh), size=(new_H, new_W), mode='bilinear', align_corners=False, antialias=True)

        # remove redundant dimensions (single channel for super-resolution GT)
        g, gh = g[:, 0], gh[0, :]

        for t in self.transforms:
            x = t(x)
            g = t(g)
            gh = t(gh)

        return torch.from_numpy(x), torch.from_numpy(g), angle, gh

if __name__ == '__main__':

    root = './data/picmus/archive_to_download/database/'
    dataset = PicmusDataset(root, sim_opt=True, res_opt=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    for batch in dataloader:
        iq = batch[0]     # [B, 2, 1, H, W]
        img = batch[1]   # [B, 2, 1, H, W]
        angle = round(float(batch[2]), 3)
        print(angle)