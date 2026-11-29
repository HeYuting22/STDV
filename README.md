# STDV

Code for **Learning Spatio-Temporal Dynamic Event Voxels for Robust Event-based Object Tracking**, IEEE TCSVT, 2026.

[Paper](https://doi.org/10.1109/TCSVT.2026.3737689)

## Installation

```bash
git clone https://github.com/Heyuting-Creator/STDV.git
cd STDV
conda create -n stdv python=3.7 -y
conda activate stdv
pip install -r requirements.txt
```

Use Linux with NVIDIA GPUs. Install the system `libjpeg-turbo` library required by `jpeg4py`.

Set `FE240_ROOT` to your processed dataset directory and `OUTPUT_DIR` to your output directory. Place the pretrained initialization checkpoint at `pretrained_models/OSTrack_ep0300.pth.tar`.

## Training

Train with two GPUs:

```bash
bash scripts/train_2gpu.sh
```

Settings are configured in `experiments/fe240.yaml`.

## Testing

Set `CHECKPOINT` to your trained model, and set `RESULTS_ROOT` and `EVALUATION_ROOT` to fresh output directories. Run testing and evaluation with:

```bash
bash scripts/test_2gpu.sh
```

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{he2026stdv,
  author  = {He, Yuting and Fan, Bin and Ren, Zhongyang and Liu, Qi and Dai, Yuchao},
  title   = {Learning Spatio-Temporal Dynamic Event Voxels for Robust Event-based Object Tracking},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3737689},
  url     = {https://doi.org/10.1109/TCSVT.2026.3737689}
}
```

## Acknowledgments

We thank the authors of [OSTrack](https://github.com/botaoye/OSTrack), [TENet](https://github.com/SSSpc333/TENet), [CEUTrack](https://github.com/Event-AHU/COESOT), [HRCEUTrack](https://github.com/ZHU-Zhiyu/High-Rank_RGB-Event_Tracker), and [ViPT](https://github.com/jiawen-zhu/ViPT) for sharing their code, which greatly facilitated our implementation.
