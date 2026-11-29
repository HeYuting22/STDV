from pathlib import Path

def coesot_sequences(base, split):
    candidates = [base.parent / 'splits' / (split + '.txt'), base / 'list.txt', base / 'list1.txt']
    for path in candidates:
        if path.is_file():
            return [s.strip() for s in path.read_text().splitlines() if s.strip()]
    raise FileNotFoundError('Provide a COESOT split file: {}'.format(candidates))

def coesot_annotation(base):
    for name in ('groundtruth.txt', 'groundtruth_rect.txt'):
        path = base / name
        if path.is_file():
            return path
    raise FileNotFoundError('Missing COESOT annotations: {}'.format(base))
