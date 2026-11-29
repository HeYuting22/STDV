
import json
from pathlib import Path
import numpy as np
import torch
from lib.train.data import transforms as tfm

class RGBBrightness(tfm.ToTensorAndJitter):
    def transform_image(self, image, brightness_factor):
        t = torch.from_numpy(image.transpose((2, 0, 1))).float().clone()
        t[:3].mul_(brightness_factor)
        return t.div_(255.).clamp_(0., 1.)

class RGBGrayscale(tfm.TransformBase):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability
    def roll(self):

        import random
        return random.random() < self.probability
    def transform_image(self, image, enabled):
        if not enabled:
            return image
        out = image.copy()
        gray = np.sum(image[:, :, :3] * np.array([.2989, .5870, .1140], dtype=np.float32), axis=2)
        out[:, :, :3] = gray[:, :, None]
        return out

def build_transforms(cfg):
    root = Path(__file__).resolve().parents[3]
    spec = json.loads((root/'augmentation.json').read_text())
    joint = tfm.Transform(RGBGrayscale(spec['gray_probability']), tfm.RandomHorizontalFlip(.5))
    cls = RGBBrightness if spec['brightness_channels'] == 'rgb' else tfm.ToTensorAndJitter
    train = tfm.Transform(cls(spec['brightness_jitter']),
                          tfm.RandomHorizontalFlip_Norm(spec['postcrop_flip_probability']),
                          tfm.Normalize(cfg.DATA.MEAN, cfg.DATA.STD))
    print('AUGMENTATION_SPEC', json.dumps(spec, sort_keys=True), flush=True)
    return joint, train
