# Overlap-guided Coarse-to-fine Correspondence Prediction for Point Cloud Registration

*Guofeng Mei<sup>\*</sup>, Xiaoshui Huang, Jian Zhang, Qiang Wu* · ICME 2022

Official PyTorch implementation of **OCFNet** for pairwise point cloud registration.
OCFNet estimates overlap, matches super-points and refines the matches into point
correspondences for RANSAC.

[Pretrained model](https://huggingface.co/Ryan-2026/OCFNet) · [Evaluation](#evaluation) · [Results](#results) · [Citation](#citation)

## Installation

The sparse backbone uses [spconv](https://github.com/traveller59/spconv) 2.x.
Choose the spconv wheel in `requirements.txt` that matches your PyTorch CUDA build.
The default is `spconv-cu126` for CUDA 12.6. Install one CUDA variant per environment.

```shell
python -m pip install -r requirements.txt
```

The reference environment uses Python 3.11, PyTorch 2.7.1 with CUDA 12.6, spconv 2.3.8,
cumm 0.7.11 and Open3D 0.19. Open3D provides RANSAC pose estimation and visualisation.
On systems with glibc 2.28, the conda-forge build of Open3D 0.19 is an option.

## Data

Run the following command from the repository root to download and extract the datasets.

```shell
bash scripts/download_data_weight.sh
```

The indoor configurations expect the 3DMatch and 3DLoMatch fragments under
`data/indoor`. For an existing dataset, link the data directory or set `dataset.root`
in the corresponding YAML files.

Benchmark evaluation also requires the ground-truth trajectories from
[Predator](https://github.com/prs-eth/OverlapPredator/tree/main/configs/benchmarks).
Place each `gt.log` beside its matching `gt.info` in
`configs/benchmarks/<benchmark>/<scene>/`.

## Pretrained model

Download [`ocfnet_3dmatch.pth`](https://huggingface.co/Ryan-2026/OCFNet)
(39 MB, 10.11 M parameters) and set `misc.pretrain` in
[`configs/test/ocfnet_geo.yaml`](configs/test/ocfnet_geo.yaml) to its local path.
The release checkpoint contains the model weights from epoch 149. To resume training
with the optimiser and scheduler state, use a full training checkpoint.

To load the weights directly in Python, install `huggingface_hub` and run

```python
import torch
from easydict import EasyDict
from huggingface_hub import hf_hub_download

from lib.utils import load_config
from models.ocfnet import OCFNet

model = OCFNet(EasyDict(load_config("configs/test/ocfnet_geo.yaml")))
path = hf_hub_download("Ryan-2026/OCFNet", "ocfnet_3dmatch.pth")
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint["state_dict"])
model.eval()
```

The spconv backbone and the original MinkowskiEngine backbone differ in their
sparse convolution and voxel indexing. Use spconv checkpoints with this release.

## Training

```shell
python main.py configs/train/ocfnet_geo.yaml
```

The default training configuration uses a batch of 12 cloud pairs and a voxel
size of 0.025 m. Checkpoints are saved in `snapshot/ocfnet_geo/checkpoints/`.
Training resumes from `model_last.pth` when available unless `misc.pretrain` is set.

| Model | Training configuration | Evaluation configuration |
| --- | --- | --- |
| OCFNet | [ocfnet_geo](configs/train/ocfnet_geo.yaml) | [ocfnet_geo](configs/test/ocfnet_geo.yaml) |
| OCFNet without coarse circle loss | [ocfnet_attn3](configs/train/ocfnet_attn3.yaml) | [ocfnet_attn3](configs/test/ocfnet_attn3.yaml) |
| CoFiNet with RoPE-3D | [ocfnet_cofinet3r](configs/train/ocfnet_cofinet3r.yaml) | [ocfnet_cofinet3r](configs/test/ocfnet_cofinet3r.yaml) |
| Predator | [predator_indoor](configs/train/predator_indoor.yaml) | [predator_indoor](configs/test/predator_indoor.yaml) |

## Evaluation

Select the benchmark with `dataset.benchmark` in the test configuration.
Keep `batch_size: 1` for one pose per pair and use the same `sinkhorn_iters` as in training.
For 3DMatch with up to 1,000 correspondences per pair, run

```shell
python main.py configs/test/ocfnet_geo.yaml
python scripts/evaluate_ocfnet.py \
    --source_path snapshot/ocfnet_geo_test/3DMatch \
    --benchmark 3DMatch --n_points 1000 \
    --exp_dir snapshot/ocfnet_geo_test/est_traj
```

For 3DLoMatch, set `dataset.benchmark` and `--benchmark` to `3DLoMatch` and pass
`--source_path snapshot/ocfnet_geo_test/3DLoMatch`. Each evaluation writes metrics to
`snapshot/ocfnet_geo_test/est_traj/<benchmark>/<samples>/result`.

### SLURM

Submit jobs from the repository root. Set the partition, QoS and account for your
cluster. The scripts use the `reg3d` Conda environment by default and accept
`CONDA_ENV` and `CONDA_ROOT` overrides.

```shell
mkdir -p logs
sbatch scripts/slurm_train_indoor.sh configs/train/ocfnet_geo.yaml
```

With a checkpoint in place, evaluate both benchmarks at 5,000, 2,500, 1,000, 500
and 250 correspondences per pair.

```shell
BENCH=3DMatch sbatch scripts/slurm_eval_sweep.sh configs/test/ocfnet_geo.yaml
BENCH=3DLoMatch sbatch scripts/slurm_eval_sweep.sh configs/test/ocfnet_geo.yaml
```

Collect the metrics after both jobs finish.

```shell
python scripts/collect_results.py snapshot/ocfnet_geo_test --markdown
```

## Results

The two models evaluated here use three rounds of interleaved self- and cross-attention.
RoPE-3D encodes relative voxel positions within each cloud. OCFNet adds overlap
prediction, overlap supervision and an overlap-aware circle loss on super-point
features. Both configurations use uniform transport marginals with a dustbin for
unmatched points. The tables report OCFNet at epoch 149 and CoFiNet with RoPE-3D
at epoch 132.

Registration recall (RR) is weighted by the number of non-consecutive pairs per
scene, with 1,279 pairs on 3DMatch and 1,726 on 3DLoMatch. Inlier ratio (IR)
uses a 0.1 m distance threshold. Feature match recall (FMR) is the fraction of
pairs with IR above 5%. IR and FMR are averaged over scenes. RR, IR and FMR
are percentages. RRE and RTE are the means of per-scene median rotation and
translation errors in degrees and metres, respectively.

The sample count is an upper bound. When the number of predicted correspondences
exceeds the limit, evaluation samples without replacement in proportion to
confidence. Otherwise, RANSAC uses all available correspondences.

### 3DMatch

<table>
<thead>
  <tr><th rowspan="2">samples</th><th colspan="5">OCFNet (spconv)</th><th colspan="5">CoFiNet with RoPE-3D</th><th colspan="5"><i>CoFiNet (published)</i></th></tr>
  <tr><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th></tr>
</thead>
<tbody>
  <tr><td align="center">5000</td><td align="right">89.2</td><td align="right">69.9</td><td align="right">96.4</td><td align="right">2.28</td><td align="right">0.072</td><td align="right">90.5</td><td align="right">70.5</td><td align="right">96.3</td><td align="right">2.26</td><td align="right">0.078</td><td align="right"><i>89.3</i></td><td align="right"><i>49.8</i></td><td align="right"><i>98.1</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">2500</td><td align="right">89.6</td><td align="right">69.9</td><td align="right">96.4</td><td align="right">2.28</td><td align="right">0.071</td><td align="right">89.4</td><td align="right">70.5</td><td align="right">96.3</td><td align="right">2.18</td><td align="right">0.075</td><td align="right"><i>88.9</i></td><td align="right"><i>51.2</i></td><td align="right"><i>98.3</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">1000</td><td align="right">89.1</td><td align="right">69.8</td><td align="right">96.4</td><td align="right">2.25</td><td align="right">0.071</td><td align="right">90.1</td><td align="right">70.4</td><td align="right">96.3</td><td align="right">2.25</td><td align="right">0.074</td><td align="right"><i>88.4</i></td><td align="right"><i>51.9</i></td><td align="right"><i>98.1</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">500</td><td align="right">88.8</td><td align="right">69.6</td><td align="right">96.4</td><td align="right">2.22</td><td align="right">0.074</td><td align="right">90.1</td><td align="right">70.1</td><td align="right">96.2</td><td align="right">2.28</td><td align="right">0.073</td><td align="right"><i>87.4</i></td><td align="right"><i>52.2</i></td><td align="right"><i>98.2</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">250</td><td align="right">89.1</td><td align="right">69.3</td><td align="right">96.5</td><td align="right">2.26</td><td align="right">0.073</td><td align="right">90.1</td><td align="right">69.7</td><td align="right">96.3</td><td align="right">2.28</td><td align="right">0.072</td><td align="right"><i>87.0</i></td><td align="right"><i>52.2</i></td><td align="right"><i>98.3</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
</tbody>
</table>

### 3DLoMatch

<table>
<thead>
  <tr><th rowspan="2">samples</th><th colspan="5">OCFNet (spconv)</th><th colspan="5">CoFiNet with RoPE-3D</th><th colspan="5"><i>CoFiNet (published)</i></th></tr>
  <tr><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th></tr>
</thead>
<tbody>
  <tr><td align="center">5000</td><td align="right">58.8</td><td align="right">35.1</td><td align="right">78.0</td><td align="right">3.39</td><td align="right">0.103</td><td align="right">58.3</td><td align="right">35.4</td><td align="right">77.1</td><td align="right">3.44</td><td align="right">0.106</td><td align="right"><i>67.5</i></td><td align="right"><i>24.4</i></td><td align="right"><i>83.1</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">2500</td><td align="right">58.6</td><td align="right">35.1</td><td align="right">78.0</td><td align="right">3.34</td><td align="right">0.103</td><td align="right">58.2</td><td align="right">35.4</td><td align="right">77.1</td><td align="right">3.42</td><td align="right">0.108</td><td align="right"><i>66.2</i></td><td align="right"><i>25.9</i></td><td align="right"><i>83.5</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">1000</td><td align="right">58.6</td><td align="right">35.1</td><td align="right">78.0</td><td align="right">3.31</td><td align="right">0.098</td><td align="right">58.1</td><td align="right">35.4</td><td align="right">77.1</td><td align="right">3.56</td><td align="right">0.102</td><td align="right"><i>64.2</i></td><td align="right"><i>26.7</i></td><td align="right"><i>83.3</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">500</td><td align="right">58.2</td><td align="right">35.0</td><td align="right">78.2</td><td align="right">3.60</td><td align="right">0.108</td><td align="right">58.4</td><td align="right">35.2</td><td align="right">77.2</td><td align="right">3.52</td><td align="right">0.107</td><td align="right"><i>63.1</i></td><td align="right"><i>26.8</i></td><td align="right"><i>83.1</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td align="center">250</td><td align="right">58.2</td><td align="right">34.7</td><td align="right">77.6</td><td align="right">3.48</td><td align="right">0.109</td><td align="right">58.0</td><td align="right">34.8</td><td align="right">76.8</td><td align="right">3.45</td><td align="right">0.102</td><td align="right"><i>61.0</i></td><td align="right"><i>26.9</i></td><td align="right"><i>82.6</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
</tbody>
</table>

### Comparison at 1,000 samples

<table>
<thead>
  <tr><th rowspan="2">method</th><th colspan="5">3DMatch</th><th colspan="5">3DLoMatch</th></tr>
  <tr><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th><th>RR</th><th>IR</th><th>FMR</th><th>RRE</th><th>RTE</th></tr>
</thead>
<tbody>
  <tr><td><b>OCFNet (spconv)</b></td><td align="right"><b>89.1</b></td><td align="right"><b>69.8</b></td><td align="right"><b>96.4</b></td><td align="right"><b>2.25</b></td><td align="right"><b>0.071</b></td><td align="right"><b>58.6</b></td><td align="right"><b>35.1</b></td><td align="right"><b>78.0</b></td><td align="right"><b>3.31</b></td><td align="right"><b>0.098</b></td></tr>
  <tr><td>CoFiNet with RoPE-3D</td><td align="right">90.1</td><td align="right">70.4</td><td align="right">96.3</td><td align="right">2.25</td><td align="right">0.074</td><td align="right">58.1</td><td align="right">35.4</td><td align="right">77.1</td><td align="right">3.56</td><td align="right">0.102</td></tr>
  <tr><td><i>CoFiNet (published)</i></td><td align="right"><i>88.4</i></td><td align="right"><i>51.9</i></td><td align="right"><i>98.1</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td><td align="right"><i>64.2</i></td><td align="right"><i>26.7</i></td><td align="right"><i>83.3</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td><i>OCFNet (published)</i></td><td align="right"><i>90.2</i></td><td align="right"><i>58.7</i></td><td align="right"><i>98.5</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td><td align="right"><i>66.7</i></td><td align="right"><i>29.5</i></td><td align="right"><i>84.0</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
  <tr><td><i>Predator (published)</i></td><td align="right"><i>90.6</i></td><td align="right"><i>57.1</i></td><td align="right"><i>96.5</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td><td align="right"><i>62.4</i></td><td align="right"><i>28.3</i></td><td align="right"><i>76.3</i></td><td align="right"><i>--</i></td><td align="right"><i>--</i></td></tr>
</tbody>
</table>

The published comparison uses 1,000 samples per pair. The CoFiNet sample counts
and results come from Table 1 of [CoFiNet](https://arxiv.org/abs/2110.14076).
Dashes indicate metrics unavailable in the published tables.

At 1,000 samples on 3DLoMatch, the spconv release achieves 58.6% RR and 35.1% IR.
The original OCFNet paper reports 66.7% RR and 29.5% IR.

### 3DLoMatch diagnostics

The per-pair diagnostic uses rotation error below 15° and translation error below
0.30 m to count registered pairs. This criterion differs from the benchmark RR
above. The oracle uses ground-truth patch pairs for fine matching.

| Configuration (epoch 149) | Pairs with few or no inliers | Registered | Mean IR |
| --- | ---: | ---: | ---: |
| OCFNet without coarse circle loss | 22.4% | 59.7% | 0.353 |
| OCFNet | 20.9% | 60.6% | 0.353 |
| Oracle with ground-truth patch pairs | 0.0% | 78.9% | 0.489 |

## Citation

If you use OCFNet in your research, please cite the ICME 2022 paper.

```bibtex
@inproceedings{mei2022overlap,
  title     = {Overlap-guided Coarse-to-fine Correspondence Prediction for Point Cloud Registration},
  author    = {Mei, Guofeng and Huang, Xiaoshui and Zhang, Jian and Wu, Qiang},
  booktitle = {IEEE International Conference on Multimedia and Expo (ICME)},
  year      = {2022}
}
```

## Acknowledgements

This implementation builds on [Predator](https://github.com/prs-eth/OverlapPredator)
and its [sparse convolution variant](https://github.com/overlappredator/OverlapPredator.Mink)
by Shengyu Huang, Zan Gojcic and collaborators. The matching and evaluation
code draws on [CoFiNet](https://github.com/haoyu94/Coarse-to-fine-correspondences).
The 3D rotary embeddings follow [Volt](https://github.com/YilmazKadir/Volt).

## License

See [LICENSE](LICENSE) for the Apache License 2.0 and [LICENSE-MIT](LICENSE-MIT)
for the original MIT copyright and permission notice.
