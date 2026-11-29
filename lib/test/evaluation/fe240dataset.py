
from pathlib import Path
from lib.release_paths import ROOT
from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList
from lib.test.utils.fe240_io import load_sequence

class FE240Dataset(BaseDataset):
    def __init__(self, split='test'):
        super().__init__()
        if split not in ('train', 'test'):
            raise ValueError('FE240 split must be train or test')
        self.base_path = Path(self.env_settings.fe240_path) / split
        self.sequence_list = (ROOT / 'splits' / (split + '.txt')).read_text().splitlines()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_name):
        frames, _, _, _, boxes, _ = load_sequence(self.base_path / sequence_name)

        return Sequence(sequence_name, frames, 'fe240', boxes)

    def __len__(self):
        return len(self.sequence_list)
