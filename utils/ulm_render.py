import numpy as np
import cv2


def render_ulm_frame(all_pts, img_size, cfg, fps, scale=None, dither=True):
    
    scale = 10 if scale is None else scale

    # for point dimension consistency
    all_pts = [p[:, :2] for p in all_pts if p.size > 0]
    
    # keep original variable
    ref_size = img_size.copy()

    if cfg.upscale_factor < scale and cfg.upscale_factor != 1:
        if dither:
            all_pts = dithering(all_pts, cfg.upscale_factor, cfg.upscale_factor)
            sres_ulm_img, velo_ulm_img = tracks2img(all_pts, img_size=ref_size, scale=scale, mode=cfg.tracking, fps=fps)
        else:
            sres_ulm_img = cv2.resize(sres_ulm_img, scale*ref_size[::-1], interpolation=cv2.INTER_CUBIC)
            sres_ulm_img[sres_ulm_img<0] = 0
    else:
        sres_ulm_img, velo_ulm_img = tracks2img(all_pts, img_size=ref_size, scale=scale, mode=cfg.tracking, fps=fps)

    return sres_ulm_img, velo_ulm_img


def dithering(points, ulm_render_scale, upscale_factor, x_factor=1, y_factor=1):
        
    # get pixel noise range (ensure noise is smaller than pixel localization)
    half_side_pixel_noise = ulm_render_scale/upscale_factor/2

    for i in range(len(points)):
        # uniform random values in [-1, +1] range
        rand_nums = 2*np.random.rand(*points[i].shape)-1

        # scale noisy points for frames with different aspect ratio
        rand_nums[:, 1] /= y_factor
        rand_nums[:, 0] /= x_factor
    
        # add dither noise
        points[i] += (half_side_pixel_noise/ulm_render_scale) * rand_nums

    return points

def tracks2img(tracks, img_size, scale=1, mode=None, fps = 1000):

    if mode is None:
        if isinstance(tracks, np.ndarray):
            mode = 'all_in'
        elif isinstance(tracks, (list, tuple)):
            mode = 'tracks'

    # init rendered output image
    img = np.zeros(np.array(img_size)*scale)
    vel = np.zeros(np.array(img_size)*scale)
    
    # catch case where point array empty
    if len(tracks) == 0:
        import warnings
        warnings.warn('No points to track')

        return img, vel

    if mode in ('all_in', 'amplitude'):
        # unravel list to numpy array
        coords = np.vstack(tracks)[:, :2] if isinstance(tracks, (list, tuple)) else tracks[:, :2]

        # get integer image coordinates
        coords = np.round(coords*scale).astype('int')

        # remove out-of-grid bubbles (ie. the grid is too small)
        valid = (0 < coords[:, 0]) & (coords[:, 0] < img_size[1]*scale) & (0 < coords[:, 1]) & (coords[:, 1] < img_size[0]*scale)

        # get valid indices and number of duplicates (counts)
        idcs, count = np.unique(coords[valid].T, axis=1, return_counts=True)

        if mode == 'amplitude':
            amplitudes = np.vstack(tracks)[:, -1]
            merged_amplitudes = []
            for i, idx in enumerate(idcs.T):
                mask = np.sum((coords[valid]==idx), 1) == 2
                assert sum(mask) == count[i]
                merged_amplitudes.append(np.mean(amplitudes[valid][mask]))
            merged_amplitudes = np.array(merged_amplitudes)
            merged_amplitudes = (merged_amplitudes - min(merged_amplitudes)) / (max(merged_amplitudes) - min(merged_amplitudes))
            #merged_amplitudes = np.round((merged_amplitudes*255)).astype('int')

            # set pixels in image
            img[idcs[1], idcs[0]] = merged_amplitudes
        else:
            # set pixels in image
            img[idcs[1], idcs[0]] = count

    else:
        Exception('Wrong mode selected')

    return img, vel