import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from typing import Union, List
from segmentation_models_pytorch import Unet

from model.u2net import U2NET, U2NETP
from model.fspcn import fSPCN
from model.slicing import Slicer
from model.beamform import delay_nonplanar, delay_planar, shift_per_angle_stacked, fnumber_mask, linear_1d_grid


class BeamLearner(nn.Module):
    def __init__(self, 
            in_ch=2, 
            tx_positions=None, 
            rx_sample_num=None, 
            x_coords=None, 
            z_coords=None, 
            fs=None, 
            t0=None, 
            f0=None, 
            c0=1540, 
            thetas=[0],
            beta=0,
            rx_fnumber=1.9,
            max_shift=None,
            upscale_factor=1,
            device='cpu',
            learn_phase=True,
            learn_apodization=True,
            learn_rx_fusion=False,
            learn_tx_fusion=True,
            integrate=True,
            slice_type=True,
            feature_extractor=None,
        ):
        super(BeamLearner,self).__init__()

        self.tx_positions = tx_positions if isinstance(tx_positions, torch.Tensor) else torch.tensor(tx_positions)
        self.thetas = thetas
        self.beta = beta
        self.fs = float(fs)
        self.t0 = float(t0)
        self.f0 = float(f0)
        self.c0 = float(c0)
        self.rx_sample_num = int(rx_sample_num) if rx_sample_num else len(z_coords)
        self.x_coords = x_coords if isinstance(x_coords, torch.Tensor) else torch.tensor(x_coords)
        self.z_coords = z_coords if isinstance(z_coords, torch.Tensor) else torch.tensor(z_coords)
        self.xx, self.zz = torch.meshgrid(self.x_coords, self.z_coords, indexing='ij')
        self._device = device

        FeatExtractor = U2NETP if feature_extractor is None else feature_extractor
        FeatExtractor = lambda x: Unet(encoder_name='resnet34', activation='sigmoid', **x) if feature_extractor is None else feature_extractor

        # phase correction
        self.learn_phase = learn_phase
        if self.learn_phase:
            self.phase_feature_extractor = FeatExtractor(in_channels=in_ch+1, classes=in_ch)
            self.interpol1d = linear_1d_grid
            self.max_shift = max_shift if max_shift else 1
            for m in self.phase_feature_extractor.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.normal_(m.weight, mean=0.0, std=1e-3)
                    nn.init.zeros_(m.bias)

        # apodization
        self.learn_apodization = learn_apodization
        self.aperture_masks = fnumber_mask(self.xx, self.zz, self.tx_positions, fnumber=rx_fnumber).swapaxes(0, 1).repeat(1, in_ch, 1, 1, 1)
        self.apod_feat_extractor = FeatExtractor({'in_channels': len(self.tx_positions), 'classes': len(self.tx_positions)}) if self.learn_apodization else lambda x: self.aperture_masks
        self.rx_merger = FeatExtractor({'in_channels': len(self.thetas), 'classes': 1}) if learn_rx_fusion else lambda x: torch.sum(x, dim=1, keepdim=True).abs()
        self.tx_merger = FeatExtractor({'in_channels': len(self.thetas), 'classes': 1}) if learn_tx_fusion else lambda x: torch.mean(x, dim=0)
        self.integrate = integrate

        if learn_rx_fusion:
            for m in self.rx_merger.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.normal_(m.weight, mean=0.0, std=1e-2)
                    nn.init.zeros_(m.bias)

        # super-resolution
        self.upscale_factor, k = int(upscale_factor), 1
        if self.upscale_factor > 1:
            if not self.integrate:
                k = 2**4
                self.slicing = Slicer(in_channels=len(self.tx_positions), k=k, lateral_dim=len(self.x_coords), slice_type=slice_type, device=self._device)
            self.super_resolve = fSPCN(upscale_factor, in_channels=k)
        self.init_shift_params()
        self.to(self._device)

    def init_shift_params(self):

        # shift parameter update
        self.delay_fun = delay_nonplanar if self.beta > 0 else delay_planar
        self.delays = lambda i: self.delay_fun(self.xx, self.zz, self.tx_positions, self.thetas[i], self.c0, beta=self.beta).swapaxes(0, 1)#.float()
        self.shift_per_angle = lambda x, idx: shift_per_angle_stacked(x, self.delays(idx), self.t0, self.fs, self.f0)
        self.phase_coord_idcs = torch.arange(0, self.rx_sample_num)[:, None].repeat(1, 1, 1, len(self.tx_positions))

    def rectify_phase(self, x):

        b, a, c, h, w = x.shape

        # stack transmit angles to batch dimension
        x = x.view(-1, *x.shape[2:])

        # decoder mapping angle(s) to x-shaped output for angle-aware phase_feature_extractor
        x_lin = torch.linspace(-1, 1, w).to(self._device)
        z_lin = torch.linspace(-1, 1, h).to(self._device)
        xx, zz = torch.meshgrid(x_lin, z_lin, indexing='xy')
        a_map = torch.stack([self.delay_fun(xx, zz, self.tx_positions, self.thetas[i], self.c0, beta=self.beta) for i in range(b*a)])
        a_map = a_map.sum(-1)[:, None]
        
        # estimation for phase rectification
        p = 2 * (self.phase_feature_extractor(torch.cat([x, a_map], dim=1)) - 0.5) * self.max_shift

        # shifting IQ data with deliberate 1-D interpolation (linear/cubic) decoupling transducers
        s = self.interpol1d(x, p + self.phase_coord_idcs)

        # unravel transmit angles from batch dimension
        s = s.view(b, a, *s.shape[1:])
        p = p.view(b, a, *p.shape[1:])

        return s, p

    def delay_and_sum(self, d):

        a, b, c = d.shape[:3]

        # itertate through transmit angles
        ys, fs = [], []
        for i in range(len(d)):
            v = self.shift_per_angle(d[i], i).float()
            w = v.flatten(0, 1).permute(0, 3, 2, 1)
            if not self.integrate: fs.append(self.slicing(w.swapaxes(-2,-1)).clone())
            if self.learn_apodization: w = w * self.apod_feat_extractor(w)
            w = w.permute(0, 3, 2, 1).view(v.shape)
            v = w * self.aperture_masks #if not self.learn_apodization else w
            y = self.rx_merger(v.flatten(0, 1).permute(0,3,1,2)).squeeze(1).reshape(b, 2, len(self.z_coords), len(self.x_coords))
            ys.append(y)

        # merge transmit angles (and imaginary number)
        y = self.tx_merger(torch.stack(ys).flatten(1, 2).permute(1,0,2,3)).squeeze(1).view(b, 2, len(self.z_coords), len(self.x_coords)) if len(d) > 1 else ys[0]

        # batched image normalization
        min_val = y.min(-1, keepdim=True)[0].min(-2, keepdim=True)[0]
        max_val = y.max(-1, keepdim=True)[0].max(-2, keepdim=True)[0]
        y = (y-min_val)/(max_val-min_val)

        # sliced feature handling
        if not self.integrate:
            f = torch.stack(fs).sum(0).view(b, 2, self.slicing.k, len(self.x_coords), len(self.z_coords)).sum(1)
            f = f / f.abs().max(2, keepdim=True)[0].max(3, keepdim=True)[0]
            f = f + y.sum(1, keepdim=True) / y.sum(1).max()
        else:
            f = y.sum(1, keepdim=True)
            f = f / f.abs().max(-1, keepdim=True)[0].max(-2, keepdim=True)[0]

        return y, f

    def forward(self, x, thetas: Union[List, torch.Tensor] = None):

        if thetas is not None: self.thetas = thetas
        
        # estimate phase shifts caused by speed-of-sound
        d, p = self.rectify_phase(x) if self.learn_phase else (x, None)

        # compute b-mode frame
        y, f = self.delay_and_sum(d.swapaxes(0, 1))

        # high-resolution b-mode frame
        h = self.super_resolve(f) if self.upscale_factor > 1 else None

        return y, d, p, h

    def _apply(self, fn):
        super(BeamLearner, self)._apply(fn)
        """ place member variables here that need to be moved with the model """

        self.phase_coord_idcs = fn(self.phase_coord_idcs)
        self.aperture_masks = fn(self.aperture_masks)
        self.x_coords = fn(self.x_coords)
        self.z_coords = fn(self.z_coords)
        self.xx = fn(self.xx)
        self.zz = fn(self.zz)
        self.tx_positions = fn(self.tx_positions)

        # if delays exists as a variable (not a function)
        import inspect
        if hasattr(self, 'delays') and not inspect.isfunction(self.delays): 
            self.delays = fn(self.delays)
        
        # change internal device variable
        self._device = str(self.phase_coord_idcs.device)

        return self
