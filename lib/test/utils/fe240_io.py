
from pathlib import Path
import re
import numpy as np

def _frame_id(path):
    match = re.search(r'(\d+)$', path.stem)
    if match is None:
        raise ValueError('Missing numeric frame index: {}'.format(path))
    return int(match.group(1))

def _frames(folder, suffixes):
    paths = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes), key=_frame_id)
    ids = [_frame_id(p) for p in paths]
    if not paths or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicate frame indices: {}'.format(folder))
    return paths, ids

def load_sequence(sequence_path, annotation_name='groundtruth_rect.txt'):
    root = Path(sequence_path)
    name = root.name
    rgb, ids = _frames(root / (name + '_aps'), {'.png', '.bmp'})
    events = []
    for window in (6, 30, 126):
        paths, event_ids = _frames(root / (name + '_H{}'.format(window)), {'.h5'})
        if event_ids != ids:
            raise ValueError('RGB/H{} frame mismatch: {}'.format(window, name))
        events.append([str(p) for p in paths])
    boxes = np.loadtxt(str(root / annotation_name), delimiter=',', ndmin=2)
    if boxes.shape != (len(rgb), 4):
        raise ValueError('Annotation/frame mismatch: {}'.format(name))
    absent = root / 'absent.txt'
    visible = np.loadtxt(str(absent), ndmin=1) if absent.exists() else np.ones(len(rgb))
    if visible.shape != (len(rgb),):
        raise ValueError('Visibility/frame mismatch: {}'.format(name))
    return [str(p) for p in rgb], events[0], events[1], events[2], boxes, visible
