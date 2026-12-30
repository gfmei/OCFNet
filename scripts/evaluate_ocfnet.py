"""
Registration Recall / Feature Match Recall / Inlier Ratio for OCFNet.

    python scripts/evaluate_ocfnet.py --source_path snapshot/<exp>/3DMatch \
        --n_points 1000 --benchmark 3DMatch --exp_dir snapshot/<exp>/est_traj

Sample up to `n_points` predicted correspondences by confidence and estimate the pose
with RANSAC following CoFiNet (https://github.com/haoyu94/Coarse-to-fine-correspondences).
The inlier ratio measures the fraction of sampled matches within the distance threshold
under the ground-truth transform.
"""
import argparse, glob, os, sys

import numpy as np
import torch
from tqdm import tqdm
from joblib import Parallel, delayed, parallel_config

cwd = os.getcwd()
sys.path.append(cwd)
from lib.benchmark import benchmark
from lib.benchmark_utils import (get_scene_split, ransac_pose_estimation_correspondences,
                                 write_est_trajectory)
from lib.utils import natural_key, setup_seed

setup_seed(0)


def benchmark_ocfnet(files, n_points, exp_dir, whichbenchmark, inlier_distance_threshold=0.1,
                     inlier_ratio_threshold=0.05):
    gt_folder = f'configs/benchmarks/{whichbenchmark}'
    exp_dir = os.path.join(exp_dir, whichbenchmark, str(n_points))
    os.makedirs(exp_dir, exist_ok=True)
    print(exp_dir)

    def one(each_file, seed):
        rng = np.random.default_rng(seed)
        data = torch.load(each_file, weights_only=False)
        src_pcd, tgt_pcd = data['src_pcd'], data['tgt_pcd']
        matches, scores = data['correspondences'], data['scores']
        n_all = matches.shape[0]
        if n_all > n_points:
            probability = (scores / scores.sum()).numpy()
            keep = rng.choice(n_all, size=n_points, replace=False, p=probability)
            matches, scores = matches[keep], scores[keep]

        if matches.shape[0]:
            src = src_pcd[matches[:, 0]] @ data['rot'].T + data['trans'].view(1, 3)
            tgt = tgt_pcd[matches[:, 1]]
            ratio = float((torch.norm(src - tgt, dim=1) < inlier_distance_threshold).float().mean())
        else:
            ratio = 0.0
        tsfm = ransac_pose_estimation_correspondences(src_pcd, tgt_pcd, matches)
        return ratio, n_all, data.get('n_coarse', 0), data.get('coarse_inlier_ratio', float('nan')), tsfm

    # Process pairs in parallel and limit nested thread pools to one thread per worker.
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        results = Parallel(n_jobs=workers)(
            delayed(one)(f, i) for i, f in enumerate(tqdm(files)))
    inlier_ratios = [r[0] for r in results]
    counts = [r[1] for r in results]
    coarse_counts = [r[2] for r in results]
    coarse_ratios = [r[3] for r in results]
    tsfm_est = [r[4] for r in results]

    write_est_trajectory(gt_folder, exp_dir, np.array(tsfm_est))
    benchmark(exp_dir, gt_folder)

    split = get_scene_split(whichbenchmark)
    per_scene = [np.mean(inlier_ratios[a:b]) for a, b in split]
    fmr = [(np.array(inlier_ratios[a:b]) > inlier_ratio_threshold).mean() for a, b in split]
    with open(os.path.join(exp_dir, 'result'), 'a') as f:
        f.write(f'Inlier ratio: {np.mean(per_scene):.3f} : +- {np.std(per_scene):.3f}\n')
        f.write(f'Feature match recall: {np.mean(fmr):.3f} : +- {np.std(fmr):.3f}\n')
        # Also report global means, which weight each pair equally across scenes.
        flat = np.asarray(inlier_ratios)
        f.write(f'Inlier ratio (global mean): {flat.mean():.3f}\n')
        f.write(f'Feature match recall (global mean): '
                f'{(flat > inlier_ratio_threshold).mean():.3f}\n')
        f.write(f'Correspondences per pair: {np.mean(counts):.0f} '
                f'(from {np.mean(coarse_counts):.0f} coarse matches)\n')
        if not np.isnan(coarse_ratios).all():
            f.write(f'Coarse inlier ratio: {np.nanmean(coarse_ratios):.3f}\n')
    print(open(os.path.join(exp_dir, 'result')).read())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_path', default=None, type=str,
                        help='path to the correspondences dumped by OCFNetTester')
    parser.add_argument('--benchmark', default='3DLoMatch', type=str, help='[3DMatch, 3DLoMatch]')
    parser.add_argument('--n_points', default=1000, type=int,
                        help='how many of the predicted correspondences RANSAC may use')
    parser.add_argument('--exp_dir', default='est_traj', type=str, help='export final results')
    args = parser.parse_args()

    files = sorted(glob.glob(f'{args.source_path}/*.pth'), key=natural_key)
    benchmark_ocfnet(files, args.n_points, args.exp_dir, args.benchmark)
