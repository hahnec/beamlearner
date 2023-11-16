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
