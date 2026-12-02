import numpy as np


def to_db(env):
    """ log-compression of an envelope image normalized to its maximum """
    env = np.abs(env)
    return 20*np.log10(env/env.max())


def round_half_away(value, decimals=1):
    """ rounding as in MATLAB's round() (half away from zero) """
    scale = 10**decimals
    return np.sign(value) * np.floor(np.abs(value)*scale + .5) / scale


def occlusion_masks(x_grid, z_grid, xc, zc, diameter, lateral_resolution, padding=1):
    """ inside disc and outside annulus around a circular occlusion as defined by the PICMUS contrast evaluation """
    r = diameter / 2
    r_in = r - padding * lateral_resolution
    r_out1 = r + padding * lateral_resolution
    r_out2 = 1.2 * np.sqrt(r_in**2 + r_out1**2)
    dist2 = (x_grid-xc)**2 + (z_grid-zc)**2
    return dist2 <= r_in**2, (dist2 >= r_out1**2) & (dist2 <= r_out2**2)


def picmus_contrast(inside_db, outside_db):
    """ PICMUS contrast score in dB, computed from log-compressed values with sample variances (as in MATLAB) """
    return 20*np.log10(np.abs(inside_db.mean()-outside_db.mean()) / np.sqrt((inside_db.var(ddof=1)+outside_db.var(ddof=1))/2))


# region metrics on the linear envelope
contrast_ratio = lambda inside, outside: 20*np.log10(inside.mean()/outside.mean())
cnr = lambda inside, outside: np.abs(inside.mean()-outside.mean()) / np.sqrt(inside.var()+outside.var())
speckle_snr = lambda region: region.mean() / region.std()


def gcnr(inside, outside, bins=256):
    """ generalized contrast-to-noise ratio (Rodriguez-Molares et al., IEEE TUFFC 2020) from histograms on shared bins """
    edges = np.histogram_bin_edges(np.concatenate([inside.ravel(), outside.ravel()]), bins=bins)
    p_in = np.histogram(inside, bins=edges)[0] / inside.size
    p_out = np.histogram(outside, bins=edges)[0] / outside.size
    return 1 - np.minimum(p_in, p_out).sum()


def region_metrics(env, inside, outside):
    """ contrast and speckle metrics for boolean region masks applied to an envelope image """
    env = np.abs(env)
    bmode = to_db(env)
    return {
        'picmus_contrast': picmus_contrast(bmode[inside], bmode[outside]),
        'contrast_ratio': contrast_ratio(env[inside], env[outside]),
        'cnr': cnr(env[inside], env[outside]),
        'gcnr': gcnr(env[inside], env[outside]),
        'speckle_snr': speckle_snr(env[outside]),
    }


def picmus_contrast_scores(env, x_axis, z_axis, occ_x, occ_z, occ_diameter, lateral_resolution, padding=1):
    """ per-occlusion PICMUS contrast in dB rounded to 0.1 dB; env: (Z, X) envelope, axes and positions in m """
    x_grid, z_grid = np.meshgrid(x_axis, z_axis)
    bmode = to_db(env)
    scores = []
    for xc, zc, diameter in zip(occ_x, occ_z, occ_diameter):
        inside, outside = occlusion_masks(x_grid, z_grid, xc, zc, diameter, lateral_resolution, padding)
        scores.append(picmus_contrast(bmode[inside], bmode[outside]))
    return round_half_away(np.array(scores), 1)


def fwhm_6db(axis, profile_db, coeff=10):
    """ -6 dB width of a profile after linear interpolation with coeff-fold sampling (PICMUS Compute_6dB_Resolution) """
    axis_interp = np.linspace(axis[0], axis[-1], len(axis)*coeff)
    profile_interp = np.interp(axis_interp, axis, profile_db)
    idcs = np.nonzero(profile_interp >= profile_interp.max()-6)[0]
    return axis_interp[idcs.max()] - axis_interp[idcs.min()]


def picmus_resolution(env, x_axis, z_axis, sca_x, sca_z, pad=1.8e-3):
    """ axial and lateral -6 dB resolution in mm per point target (K, 2); env: (Z, X) envelope, axes and positions in m """
    bmode = to_db(env)
    x_grid, z_grid = np.meshgrid(x_axis, z_axis)
    rois = [(x_grid > x-pad) & (x_grid < x+pad) & (z_grid > z-pad) & (z_grid < z+pad) for x, z in zip(sca_x, sca_z)]
    roi_map = sum(k*roi for k, roi in enumerate(rois, 1))
    scores = []
    for k in range(1, len(rois)+1):
        idz, idx = np.nonzero(roi_map == k)
        z_sl, x_sl = slice(idz.min(), idz.max()+1), slice(idx.min(), idx.max()+1)
        patch = np.where(roi_map == k, bmode, bmode.min())
        iz, ix = np.unravel_index(np.argmax(patch), patch.shape)
        res_axial = fwhm_6db(z_axis[z_sl]*1e3, patch[z_sl, ix])
        res_lateral = fwhm_6db(x_axis[x_sl]*1e3, patch[iz, x_sl])
        scores.append((res_axial, res_lateral))
    return np.array(scores)
