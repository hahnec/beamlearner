import torch
import numpy as np


def align_points(masks, gt_pts, cfg=None):
    
    # gt points alignment
    gt_points = []
    for batch_gt_pts in gt_pts:
        nan_mask = torch.isnan(batch_gt_pts.squeeze()).sum(-1) > 0
        gt_rearranged = batch_gt_pts[~nan_mask].T if nan_mask.numel() > 1 else batch_gt_pts[nan_mask].T.squeeze(1)
        gt_rearranged = np.array(gt_rearranged)[:, ::-1] - np.array([[cfg.origin_x], [cfg.origin_z]]) if len(gt_rearranged) > 0 else gt_rearranged
        gt_points.append(gt_rearranged)

    # extract indices from predicted map
    es_indices = torch.nonzero(masks.squeeze(1))
    es_indices = es_indices.double().cpu().numpy()
    confidence = masks.squeeze(1)[es_indices.swapaxes(0, 1)].double().cpu().numpy()[None, :] if es_indices.size > 0 else np.array([])

    # estimated points alignment
    es_points = []
    for i in range(cfg.batch_size):
        es_pts = es_indices[es_indices[:, 0]==i, 1:].T
        es_pts /= cfg.upscale_factor
        es_pts = np.flipud(es_pts)
        es_pts = np.vstack([es_pts, confidence[:, es_indices[:, 0]==i]]) if confidence.size > 0 else es_pts

        es_points.append(es_pts)

    return es_points, gt_points


def get_pala_error(es_points: np.ndarray, gt_points: np.ndarray, tol=1/4):

    results = []
    for es_pts, gt_pts in zip(es_points, gt_points):
        if gt_pts.size == 0:
            continue

        result = rmse_unique(es_pts[:2].T, gt_pts[:2].T, tol=tol)
        results.append(result)

    return results


def rmse_unique(pt_array, gt_array, tol=1/4):

    if pt_array.size == 0:
        return float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN'), float('NaN')

    mask = np.ones(len(pt_array), dtype=bool)
    fn_num = 0

    errs = []
    for gt in gt_array:
        ssd = ((pt_array-gt)**2).sum(-1)**.5
        err, idx = np.min(ssd), np.argmin(ssd)
        if err < tol: #and mask[idx]:
            errs.append(err)
            mask[idx] = False
        else:
            fn_num += 1
    
    fp_num = sum(mask)
    tp_num = len(errs)

    jaccard_index = lambda tp, fn, fp: tp/(fn+tp+fp)
    jaccard = jaccard_index(tp_num, fn_num, fp_num) * 100
    precision = tp_num/(fp_num+tp_num) * 100 if fp_num+tp_num != 0 else 0
    recall = tp_num/(fn_num+tp_num) * 100 if fn_num+tp_num != 0 else 0

    rmse = np.nanmean(errs) if len(errs) > 0 else float('NaN')

    return rmse, precision, recall, jaccard, tp_num, fp_num, fn_num


def localization_errors(pt_array, gt_array, tol=1/4, one_to_one=False):
    """
    Match estimated to ground-truth points within distance tol (in wavelengths) and return per-frame scores.

    pt_array: (N, 2) estimated points, gt_array: (M, 2) ground-truth points, columns in (lateral, axial) order
    one_to_one=False reproduces rmse_unique (nearest estimate per GT point, an estimate may match several GT points)
    one_to_one=True uses an optimal one-to-one assignment (Hungarian) restricted to pairs closer than tol
    """

    pt_array = np.asarray(pt_array, dtype=float).reshape(-1, 2)
    gt_array = np.asarray(gt_array, dtype=float).reshape(-1, 2)
    n_pt, n_gt = len(pt_array), len(gt_array)

    if n_pt == 0 or n_gt == 0:
        diffs = np.zeros((0, 2))
        tp_num, fp_num, fn_num = 0, n_pt, n_gt
    else:
        dist = np.linalg.norm(pt_array[None, :, :] - gt_array[:, None, :], axis=-1)
        if one_to_one:
            from scipy.optimize import linear_sum_assignment
            # invalid pairs get a prohibitive cost so that the number of valid matches is maximized first
            gt_idx, pt_idx = linear_sum_assignment(np.where(dist < tol, dist, 1e6))
        else:
            gt_idx, pt_idx = np.arange(n_gt), np.argmin(dist, axis=1)
        valid = dist[gt_idx, pt_idx] < tol
        gt_idx, pt_idx = gt_idx[valid], pt_idx[valid]
        diffs = pt_array[pt_idx] - gt_array[gt_idx]
        tp_num = len(gt_idx)
        fp_num = n_pt - len(np.unique(pt_idx))
        fn_num = n_gt - tp_num

    return {**error_stats(diffs), **detection_stats(tp_num, fp_num, fn_num), 'diffs': diffs}


def error_stats(diffs):

    if len(diffs) == 0:
        return {'mean_err': float('NaN'), 'rmse': float('NaN'), 'rmse_lat': float('NaN'), 'rmse_ax': float('NaN')}

    dists = np.linalg.norm(diffs, axis=-1)

    return {
        'mean_err': np.mean(dists),
        'rmse': np.sqrt(np.mean(dists**2)),
        'rmse_lat': np.sqrt(np.mean(diffs[:, 0]**2)),
        'rmse_ax': np.sqrt(np.mean(diffs[:, 1]**2)),
    }


def detection_stats(tp_num, fp_num, fn_num):

    ratio = lambda num, den: num/den * 100 if den > 0 else float('NaN')

    return {
        'precision': ratio(tp_num, tp_num+fp_num),
        'recall': ratio(tp_num, tp_num+fn_num),
        'jaccard': ratio(tp_num, tp_num+fp_num+fn_num),
        'tp': tp_num, 'fp': fp_num, 'fn': fn_num,
    }


def pool_localization_errors(results):
    """
    Aggregate per-frame results of localization_errors over a test set: errors and counts are pooled over all
    frames (micro-average) instead of averaging per-frame scores, and frame-wise mean and std of the RMSE are added.
    """

    diffs = np.concatenate([r['diffs'] for r in results]) if len(results) > 0 else np.zeros((0, 2))
    counts = [sum(r[k] for r in results) for k in ('tp', 'fp', 'fn')]
    frame_rmse = np.array([r['rmse'] for r in results], dtype=float)
    frame_rmse = frame_rmse[~np.isnan(frame_rmse)]

    return {
        **error_stats(diffs),
        **detection_stats(*counts),
        'frame_rmse_mean': np.mean(frame_rmse) if len(frame_rmse) > 0 else float('NaN'),
        'frame_rmse_std': np.std(frame_rmse) if len(frame_rmse) > 0 else float('NaN'),
        'frames': len(results),
    }
