import os
import os.path
import torch
import numpy as np
import pandas
import csv
import h5py
from glob import glob
from collections import OrderedDict
from .base_video_dataset import BaseVideoDataset
from lib.train.data import jpeg4py_loader_w_failsafe
from lib.train.admin import env_settings
from lib.train.dataset.depth_utils import get_x_frame


class FE240(BaseVideoDataset):


    def __init__(self, root=None, dtype='rgbrgb', split='train', image_loader=jpeg4py_loader_w_failsafe):

        root = env_settings().fe240_dir if root is None else root
        assert split in ['train', 'val'], 'Only support train and val split in FE240, got {}'.format(split)
        super().__init__('FE240', root, image_loader)

        self.dtype = dtype
        self.split = split
        self.sequence_list = self._build_sequence_list()
        self._cache_all_frame_paths()

    def _build_sequence_list(self):

        if self.split == 'train':
            file_path = os.path.join(os.path.dirname(__file__), '../../../splits/train.txt')
        elif self.split == 'val':
            file_path = os.path.join(os.path.dirname(__file__), '../../../splits/train.txt')
        else:
            raise ValueError(f"Unknown split: {self.split}")
        sequence_list = pandas.read_csv(file_path, header=None).values.flatten().tolist()

        return sequence_list

    @staticmethod
    def _frame_stem(path):
        return os.path.splitext(os.path.basename(path))[0]

    @staticmethod
    def _frame_id_from_stem(stem):
        return int(stem.replace('frame', ''))

    @staticmethod
    def _is_valid_event_file(path):
        if os.path.getsize(path) == 0:
            return False
        try:
            with h5py.File(path, 'r') as f:
                return 'voxel_grid' in f
        except OSError:
            return False

    def _cache_all_frame_paths(self):
        self.vis_paths_cache = {}
        self.event_paths_cache = {}
        self.frame_ids_cache = {}

        for seq in self.sequence_list:
            seq_path = os.path.join(self.root, seq)
            img_dir = os.path.join(seq_path, seq + '_aps')
            if os.path.exists(os.path.join(img_dir, 'frame0000.png')):
                vis_files = glob(os.path.join(img_dir, '*.png'))
            else:
                vis_files = glob(os.path.join(img_dir, '*.bmp'))
            vis_map = {self._frame_stem(path): path for path in vis_files}

            event_maps = {}
            for suffix in ['_H6', '_H30', '_H126']:
                event_dir = os.path.join(seq_path, seq + suffix)
                if not os.path.exists(event_dir):
                    print(f"Warning: Event dir {event_dir} not found!")
                    event_maps[suffix] = {}
                    continue
                event_files = glob(os.path.join(event_dir, '*.h5'))
                valid_event_files = [path for path in event_files if self._is_valid_event_file(path)]
                if len(valid_event_files) != len(event_files):
                    print(
                        f"Warning: sequence {seq}{suffix} ignores "
                        f"{len(event_files) - len(valid_event_files)} invalid h5 files"
                    )
                event_maps[suffix] = {self._frame_stem(path): path for path in valid_event_files}

            common_stems = set(vis_map.keys())
            for event_map in event_maps.values():
                common_stems &= set(event_map.keys())
            common_stems = sorted(common_stems, key=self._frame_id_from_stem)
            if len(common_stems) == 0:
                raise RuntimeError(f"No aligned RGB/event frames found for sequence {seq}")

            all_counts = [len(vis_map)] + [len(event_maps[suffix]) for suffix in ['_H6', '_H30', '_H126']]
            if len(set(all_counts + [len(common_stems)])) != 1:
                print(f"Warning: sequence {seq} uses {len(common_stems)} aligned frames from counts {all_counts}")

            self.vis_paths_cache[seq] = [vis_map[stem] for stem in common_stems]
            self.event_paths_cache[seq] = {
                suffix: [event_maps[suffix][stem] for stem in common_stems]
                for suffix in ['_H6', '_H30', '_H126']
            }
            self.frame_ids_cache[seq] = [self._frame_id_from_stem(stem) for stem in common_stems]


    def _build_event_path(self, seq_path, frame_id, suffix):

        event_dir = os.path.join(seq_path, seq_path.split("/")[-1] + suffix)
        return os.path.join(event_dir, f'frame{frame_id:04}.h5')

    def _get_frame_path(self, seq_path, frame_id):
        seq_name = seq_path.split("/")[-1]


        try:
            vis_path = self.vis_paths_cache[seq_name][frame_id]
        except IndexError:
            print(f"Frame {frame_id} not found in sequence {seq_name}")
            raise


        try:
            vis_path = self.vis_paths_cache[seq_name][frame_id]
            event_path1 = self.event_paths_cache[seq_name]['_H6'][frame_id]
            event_path3 = self.event_paths_cache[seq_name]['_H30'][frame_id]
            event_path5 = self.event_paths_cache[seq_name]['_H126'][frame_id]
        except (IndexError, KeyError) as e:
            print(f"Error accessing frame {frame_id} in sequence {seq_name}: {e}")
            raise


        return vis_path, event_path1, event_path3, event_path5

    def get_name(self):
        return 'fe240'

    def has_class_info(self):
        return False

    def has_occlusion_info(self):
        return True

    def get_num_sequences(self):
        return len(self.sequence_list)

    def _annotation_path(self, seq_path):
        return os.path.join(seq_path, 'groundtruth_rect.txt')

    def _read_bb_anno(self, seq_path):
        bb_anno_file = self._annotation_path(seq_path)

        gt = pandas.read_csv(bb_anno_file, delimiter=',', header=None, dtype=np.float32, na_filter=True, low_memory=False).values
        seq_name = os.path.basename(seq_path)
        if hasattr(self, 'frame_ids_cache') and seq_name in self.frame_ids_cache:
            gt = gt[self.frame_ids_cache[seq_name]]
        return torch.tensor(gt)

    def _read_target_visible(self, seq_path):

        occlusion_file = os.path.join(seq_path, "absent.txt")

        with open(occlusion_file, 'r', newline='') as f:
            occlusion = torch.ByteTensor([int(v[0]) for v in list(csv.reader(f))])

        seq_name = os.path.basename(seq_path)
        if hasattr(self, 'frame_ids_cache') and seq_name in self.frame_ids_cache:
            occlusion = occlusion[self.frame_ids_cache[seq_name]]

        target_visible = occlusion

        return target_visible

    def _get_img_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id], self.sequence_list[seq_id] + "_aps")

    def _get_sequence_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id])

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)

        valid = (bbox[:, 2] > 5.0) & (bbox[:, 3] > 5.0)
        visible = valid
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame(self, seq_path, frame_id):


        color_path, event_path1, event_path3, event_path5 = self._get_frame_path(seq_path, frame_id)
        img = get_x_frame(color_path, event_path1, event_path3, event_path5, dtype=self.dtype, depth_clip=False)

        return img

    def _get_event_frame(self,seq_path, frame_id):
        color_path, event_path = self._get_frame_path(seq_path, frame_id)
        return event_path

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)


        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for ii, f_id in enumerate(frame_ids)]


        frame_list = [self._get_frame(seq_path, f_id) for ii, f_id in enumerate(frame_ids)]

        object_meta = OrderedDict({'object_class_name': None,
                                   'motion_class': None,
                                   'major_class': None,
                                   'root_class': None,
                                   'motion_adverb': None})

        return frame_list, anno_frames, object_meta
