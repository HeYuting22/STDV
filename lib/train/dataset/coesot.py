from pathlib import Path
from .fe240 import FE240
from lib.train.admin import env_settings
from lib.test.utils.dataset_paths import coesot_sequences, coesot_annotation

class COESOT(FE240):
    def __init__(self, root=None, **kwargs):
        split = kwargs.get('split', 'train')
        if root is None:
            env = env_settings()
            root = env.coesot_val_dir if split == 'val' else env.coesot_dir
        super().__init__(root=root, **kwargs)

    def _build_sequence_list(self):
        return coesot_sequences(Path(self.root), self.split)

    def _annotation_path(self, seq_path):
        return str(coesot_annotation(Path(seq_path)))

    def get_name(self):
        return 'coesot'
