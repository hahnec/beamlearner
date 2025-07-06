import math
import torch


def bf_das_t(rf, param, compound_opt=True, stack_imaginary=False, db_opt=False):

    x, z = torch.meshgrid(torch.tensor(param['param_x']), torch.tensor(param['param_z']), indexing="ij")
    x = x.T
    z = z.T

    iq_frame = torch.zeros_like(x, dtype=rf.dtype)
    angle_num = len(param['angles_list'])

    if not compound_opt:
        iq_frame = iq_frame[None, ...].expand(angle_num, -1, -1)

    # iterate through transmitted angles
    for k in range(angle_num):
        param['theta'] = torch.tensor(param['angles_list'][k])
        # RF dimensions: angles x rf-samples x channels
        rf_angle = rf[k, ...]
        if compound_opt:
            # accumulate receiver delay and sum
            iq_frame += bf_das_rx_vector_split(rf_angle, param, x, z)
        else:
            # append receiver delay and sum
            iq_frame[k, ...] = bf_das_rx_vector_split(rf_angle, param, x, z)

    # stack real and imaginary components
    if stack_imaginary:
        iq_frame = torch.cat((iq_frame.real[:, None], iq_frame.imag[:, None]), dim=1)

    # ensure positive values only
    iq_frame = torch.abs(iq_frame)

    # rescale intensity
    bmode = 20 * torch.log10(iq_frame.clamp(min=1e-10))

    # remove infs and NaNs
    bmode[torch.isnan(bmode) | torch.isinf(bmode)] = torch.min(bmode[torch.isfinite(bmode)])

    # normalize
    bmode -= bmode.max()

    return bmode if db_opt else iq_frame

def bf_das_rx_vector_split(signal, param, x, z, fnumber=1.9, beta=0):

    # get delays
    if beta > 0:
        taus = delay_nonplanar(x, z, param['xe'], param['theta'], param['c'], beta)
    else:
        taus = delay_planar(x, z, param['xe'], param['theta'], param['c'])
    shifted_signal = shift_per_angle(signal, taus, param['t0'], param['fs'], param['f0'])
    aperture_weights = fnumber_mask(x, z, param['xe'], fnumber=fnumber)
    bmode = integrate(shifted_signal, aperture_weights)

    return bmode

def delay_nonplanar(x, z, tx_positions, theta=0, c0=1540, beta=1e-8):

    # Virtual source (non-planar wave assumption)
    width = tx_positions[-1] - tx_positions[0]  # Extent of the phased-array
    vsource = [-width * math.cos(theta) * math.sin(theta) / beta, -width * math.cos(theta) ** 2 / beta]

    # Find transmit travel distances considering the virtual source
    dtx = torch.hypot(x - vsource[0], z - vsource[1]) - \
        torch.hypot((torch.abs(vsource[0]) - width / 2) * (torch.abs(vsource[0]) > width / 2), vsource[1])

    ch_num = len(tx_positions)
    drxs = torch.hypot(x[:, :, None] - tx_positions, z[:, :, None])
    taus = (dtx[:, :, None] + drxs) / c0

    return taus

def delay_planar(x, z, tx_positions, theta=0.0, c0=1540.0, *args, **kwargs):

    # Transmit delay for plane wave: project along propagation direction
    dtx = x * math.sin(theta) + z * math.cos(theta)

    # Receive delay: Euclidean distance from each point (x, z) to each receiver element
    drxs = torch.sqrt((x[:, :, None] - tx_positions[None, None, :])**2 + z[:, :, None]**2)

    # Total delay
    taus = (dtx[:, :, None] + drxs) / c0
    return taus

def shift_per_angle(signal, taus, t0, fs, f0):

    # convert phase-shift delays into sample indices (masking outliers)
    idcs_tau = (taus - t0) * fs
    idcs_mask = (idcs_tau < 0) | (idcs_tau > signal.shape[0]-2)
    idcs_tau[idcs_mask] = -1 # arbitrary index for masked positions

    # prepare shift indices
    idcs_tau = idcs_tau.view(-1, idcs_tau.shape[-1])    # flatten tau indices
    idcs_floor = torch.floor(idcs_tau).to(torch.int64)  # floor number of samples

    l_samples = signal[idcs_floor, torch.arange(idcs_floor.shape[1])[None, :]]#.squeeze()
    r_samples = signal[idcs_floor + 1, torch.arange(idcs_floor.shape[1])[None, :]]#.squeeze()

    # interpolate
    signal_shifted = l_samples * (idcs_floor + 1 - idcs_tau) + r_samples * (idcs_tau - idcs_floor)
    signal_shifted = signal_shifted.view(taus.shape)    # unflatten interpolated signal

    # mask values outside the index range
    signal_shifted[idcs_mask] = 0

    # IQ to RF conversion
    if not torch.all(torch.isreal(signal_shifted)):
        signal_shifted = signal_shifted * torch.exp(2 * 1j * torch.pi * f0 * taus)

    return signal_shifted

def shift_per_angle_stacked_(signal, taus, t0, fs, f0, method='linear'):

    b, c, h, w = signal.shape
    b, a, n, w = taus.shape if len(taus.shape) == 4 else (b, *taus.shape)

    # convert phase-shift delays into sample indices (masking outliers)
    idcs_tau = (taus - t0) * fs
    idcs_mask = (idcs_tau < 1) | (idcs_tau > h-2)
    idcs_tau[idcs_mask] = -1 # arbitrary index for masked positions

    # prepare shift indices
    #cidx = signal.shape[-2]-1-(int(idcs_tau.max())+2)   # safeguard for index larger than image
    idcs_tau = idcs_tau.reshape(-1, idcs_tau.shape[-1])    # flatten tau indices
    idcs_floor = torch.floor(idcs_tau).to(torch.int64)  # floor number of samples
    tx_idcs = torch.arange(idcs_floor.shape[1])[None, :]

    alpha = idcs_tau - idcs_floor

    l1_samples = signal[:, :, idcs_floor+0, tx_idcs]
    r1_samples = signal[:, :, idcs_floor+1, tx_idcs]

    # 1-D interpolate
    if method == 'cubic':
        # cubic interpolation using Hermite splines
        l2_samples = signal[:, :, idcs_floor-1, tx_idcs]
        r2_samples = signal[:, :, idcs_floor+2, tx_idcs]
        #signal_shifted = (-alpha * (alpha - 1) * (alpha - 2) * l2_samples +
        #                    (2 * alpha * (alpha - 2) * (alpha - 3) * l1_samples) -
        #                    (alpha * (alpha - 1) * (alpha - 3) * r1_samples) +
        #                    (alpha * (alpha - 1) * (alpha - 2) * r2_samples)) / 6.0

        signal_shifted = (0.5 * (r1_samples - l2_samples) * alpha**3
                        + (l2_samples - 2.5 * l1_samples + 2.0 * r1_samples - 0.5 * r2_samples) * alpha**2
                        + 0.5 * (r1_samples - l2_samples) * alpha
                        + l1_samples)
    else:
        # linear
        signal_shifted = l1_samples * (1-alpha) + r1_samples * alpha

    signal_shifted = signal_shifted.view(b, c, a, n, w)    # unflatten interpolated signal

    # mask values outside the index range
    signal_shifted[idcs_mask.repeat(b, c, 1, 1, 1)] = 0

    # convert to complex numbers
    if signal_shifted.shape[1] == 2:
        signal_shifted = torch.complex(signal_shifted[:, 0], signal_shifted[:, 1])

    # IQ to RF conversion
    if torch.is_complex(signal_shifted):
        signal_shifted = signal_shifted * torch.exp(2 * 1j * torch.pi * f0 * taus)
        signal_shifted = torch.stack([signal_shifted.real, signal_shifted.imag], dim=1)

    return signal_shifted

def shift_per_angle_stacked(signal, taus, t0, fs, f0, method='linear'):
    # signal: (B, C, H, W)
    # taus: (B, A, N, W) or (B, N, W)

    B, C, H, W = signal.shape
    if len(taus.shape) == 4:
        B_, A, N, W_ = taus.shape
        assert B_ == B and W_ == W, "Mismatch between taus width and signal width"
    elif len(taus.shape) == 3:
        A, N, W_ = taus.shape
        assert W_ == W, "Mismatch between taus width and signal width"
        taus = taus.unsqueeze(0)
        
    # --- Step 1: compute normalized grid coordinates for grid_sample ---
    idcs_tau = (taus - t0) * fs  # sample indices along H (time axis)
    y = idcs_tau / (H - 1) * 2 - 1  # normalize to [-1, 1]

    # dummy x: expand to match taus
    x = torch.linspace(-1, 1, steps=W, device=taus.device)
    x = x.view(1, 1, 1, W).expand(B, A, N, W)

    # grid: (B*A*N, W, 2)
    grid = torch.stack((x, y.expand(B, A, N, W)), dim=-1)           # (B, A, N, W, 2)
    grid = grid.view(B * A * N, W, 2)            # flatten for grid_sample

    # --- Step 2: prepare signal and repeat to match grid_sample batch ---
    signal_exp = signal.unsqueeze(1).unsqueeze(2)  # (B,1,1,C,H,W)
    signal_exp = signal_exp.expand(B, A, N, C, H, W)
    signal_exp = signal_exp.reshape(-1, C, H, W)   # (B*A*N, C, H, W)
    if signal_exp.dtype != grid.dtype: signal_exp = signal_exp.to(grid.dtype)

    # --- Step 3: Interpolate using grid_sample ---
    mode = 'bilinear' if method == 'linear' else 'bicubic'
    sampled = torch.nn.functional.grid_sample(signal_exp, grid.unsqueeze(1), mode=mode,
                            padding_mode='zeros', align_corners=True)
    # output: (B*A*N, C, 1, W)
    sampled = sampled.squeeze(2)  # -> (B*A*N, C, W)

    # --- Step 4: Reshape back to (B, C, A, N, W) ---
    sampled = sampled.view(B, A, N, C, W).permute(0, 3, 1, 2, 4)  # (B, C, A, N, W)

    # --- Step 5: Convert to complex and shift in frequency ---
    if C == 2:
        shifted = torch.complex(sampled[:,0], sampled[:,1])
        shifted = shifted * torch.exp(2j * torch.pi * f0 * taus)
        sampled = torch.stack([shifted.real, shifted.imag], dim=1)  # (B, 2, A, N, W)

    return sampled

def linear_1d(signal, indices):
    b, c, h, w = signal.shape

    # Flatten the signal and indices
    signal = signal.reshape(b * c, 1, h, w)
    indices = indices.reshape(b * c, 1, h, w)

    # Calculate the floor indices
    indices_floor = indices.floor().long()

    # Calculate the fractional part
    alpha = indices - indices_floor

    # Adjust indices for boundary conditions
    indices_floor = torch.clamp(indices_floor, 0, h - 2)

    # Gather left and right values
    l_samples = signal.gather(2, indices_floor + 0)
    r_samples = signal.gather(2, indices_floor + 1)

    # Linear interpolation
    interpolated_signal = (1-alpha) * l_samples + alpha * r_samples

    return interpolated_signal.view(b, c, h, w)

def linear_1d_grid(signal, indices, mode='bilinear'):
    """
    differentiable linear interpolation along height using F.grid_sample.

    signal:   (B, C, H, W)
    indices:  (B, C, H, W), values in [0, H - 1]
    returns:  (B, C, H, W)
    """
    B, C, H, W = signal.shape

    # Normalize indices to [-1, 1] for grid_sample
    y_normalized = (indices / (H - 1)) * 2 - 1  # (B, C, H, W)

    # Create an x grid: linspace from -1 to 1 for width, broadcast to match (B, C, H, W)
    x = torch.linspace(-1, 1, W, device=signal.device)
    x_grid = x.view(1, 1, 1, W).expand(B, C, H, W)  # (B, C, H, W)

    # Stack x and y to form the sampling grid
    grid = torch.stack((x_grid, y_normalized), dim=-1)  # (B, C, H, W, 2)

    # Reshape to (B * C, H, W, 2)
    grid = grid.view(B * C, H, W, 2)

    # Reshape signal to (B * C, 1, H, W)
    signal = signal.view(B * C, 1, H, W)

    # Sample using grid_sample
    sampled = torch.nn.functional.grid_sample(
        signal,
        grid,
        mode=mode,
        align_corners=True,
        padding_mode='border'  # or 'zeros' depending on your desired edge behavior
    )

    # Output shape: (B * C, 1, H, W) → reshape to (B, C, H, W)
    return sampled.view(B, C, H, W)

def cubic_1d(signal, indices):
    b, c, h, w = signal.shape

    # Flatten the signal and indices
    signal = signal.view(b * c, 1, h, w)
    indices = indices.view(b * c, 1, h, w)

    # Calculate the floor indices
    indices_floor = indices.floor().long()

    # Calculate the fractional part
    alpha = indices - indices_floor

    # Adjust indices for boundary conditions
    indices_floor = torch.clamp(indices_floor, 1, h - 3)

    # Gather adjacent values
    p0 = signal.gather(2, indices_floor - 1)
    p1 = signal.gather(2, indices_floor + 0)
    p2 = signal.gather(2, indices_floor + 1)
    p3 = signal.gather(2, indices_floor + 2)

    # Cubic interpolation using Hermite splines
    interpolated_signal = (-alpha * (alpha - 1) * (alpha - 2) * p0 +
                          (2 * alpha * (alpha - 2) * (alpha - 3) * p1) -
                          (alpha * (alpha - 1) * (alpha - 3) * p2) +
                          (alpha * (alpha - 1) * (alpha - 2) * p3)) / 6.0

    return interpolated_signal.view(b, c, h, w)

def fnumber_mask(x, z, tx_positions, fnumber=1.9):

    # F-number mask
    mask = torch.abs(x[:, :, None] - tx_positions) < z[:, :, None] / fnumber / 2

    return mask

def integrate(shifted_signal, aperture_weights):
    """ sum delayed channel data after weights application """
    return torch.sum(shifted_signal * aperture_weights, dim=-1)

def load_rf_and_params():
    
    import h5py
    with h5py.File('./beamform_testdata/rf_frame_0.h5', 'r') as f:
        rf = f['data'][()]

    import numpy as np
    loaded_data = np.load('./beamform_testdata/param_0.npz')
    from utils.dict_dot import convert_to_dot_notation
    param = convert_to_dot_notation({})
    param.param_x = loaded_data['param_x']
    param.param_z = loaded_data['param_z']
    param.xe = loaded_data['xe']
    param.c = loaded_data['c']
    param.t0 = loaded_data['t0']
    param.fs = loaded_data['fs']
    param.f0 = loaded_data['f0']
    param.Nelements = loaded_data['Nelements']
    param.angles_list = loaded_data['angles_list']

    return rf, param

if __name__ == '__main__':

    rf, param = load_rf_and_params()

    rf = torch.tensor(rf)
    #rf = torch.stack((rf.real, rf.imag), dim=1).float()
    rf.requires_grad = True
    timg = bf_das_t(rf, param)

    timg.sum().backward()
    gradients = rf.grad

    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 1)
    axs.imshow(timg.detach())
    plt.show()
