import os
from lib.release_paths import ROOT, DATA, OUTPUT, COESOT_DATA
class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = str(OUTPUT)
        self.tensorboard_dir = str(OUTPUT / 'tensorboard')
        self.pretrained_networks = str(ROOT / 'pretrained_models')
        self.fe240_dir = str(DATA / 'train')
        self.fe240_val_dir = str(DATA / 'train')
        self.coesot_dir = str(COESOT_DATA / 'train')
        self.coesot_val_dir = str(COESOT_DATA / 'val')
        if os.environ.get('AUG_SMOKE_STEPS'):
            self.tensorboard_dir = os.path.join(os.environ['AUG_SMOKE_OUTPUT'], 'tensorboard')
