from pathlib import Path
from .fe240dataset import FE240Dataset
from .data import BaseDataset, Sequence
from lib.test.utils.fe240_io import load_sequence
from lib.test.utils.dataset_paths import coesot_sequences, coesot_annotation

class COESOTDataset(FE240Dataset):
    def __init__(self, split='test'):
        BaseDataset.__init__(self)
        if split not in ('train', 'val', 'test'):
            raise ValueError('Unsupported COESOT split: {}'.format(split))
        self.base_path = Path(self.env_settings.coesot_path) / split
        self.sequence_list = coesot_sequences(self.base_path, split)

    def _construct_sequence(self, sequence_name):
        path = self.base_path / sequence_name
        frames, _, _, _, boxes, _ = load_sequence(path, coesot_annotation(path).name)
        return Sequence(sequence_name, frames, 'coesot', boxes)
