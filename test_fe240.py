import os
import cv2
import sys
from os.path import join, isdir, abspath, dirname
import numpy as np
import argparse
prj = dirname(__file__)
if prj not in sys.path:
    sys.path.append(prj)

from lib.test.tracker.ostrack import OSTrack
import lib.test.parameter.ostrack as rgbe_params
from lib.train.dataset.depth_utils import get_x_frame
import multiprocessing
import torch
import time
import re

prv_images = 0

def digit_count(rgb_filename, rgb_path, event_base_dir, seq_name):
    match = re.match(r'frame(\d+)\.\w+', rgb_filename)
    if not match:
        raise ValueError(f"无效文件名格式: {rgb_filename}")

    number = int(match.group(1))
    prv_num = number - 1
    prv_str = f"frame{prv_num:04d}"

    rgb_ext = os.path.splitext(rgb_filename)[1]
    prv_path = rgb_path.replace(rgb_filename, f"{prv_str}{rgb_ext}")


    prv_event = os.path.join(event_base_dir, seq_name, f"{seq_name}_H6", f"{prv_str}.h5")
    prv_event1 = os.path.join(event_base_dir, seq_name, f"{seq_name}_H30", f"{prv_str}.h5")
    prv_event2 = os.path.join(event_base_dir, seq_name, f"{seq_name}_H126", f"{prv_str}.h5")

    return prv_path, prv_event, prv_event1, prv_event2


def get_x_prvframe(rgb_path, image, params, event_base_dir):
    parts = rgb_path.split('/')
    rgb_filename = parts[-1]
    seq_name = parts[-3]

    if rgb_filename in ['frame0001.bmp', 'frame0001.png']:
        return np.zeros_like(image)

    prv_path, prv_event, prv_event1, prv_event2 = digit_count(rgb_filename, rgb_path, event_base_dir, seq_name)

    if not os.path.exists(prv_path):
        raise FileNotFoundError(f"RGB文件不存在: {prv_path}")
    if not os.path.exists(prv_event):
        raise FileNotFoundError(f"事件文件不存在: {prv_event}")
    if not os.path.exists(prv_event1):
        raise FileNotFoundError(f"事件文件不存在: {prv_event1}")
    if not os.path.exists(prv_event2):
        raise FileNotFoundError(f"事件文件不存在: {prv_event2}")

    prv_image = get_x_frame(prv_path, prv_event, prv_event1, prv_event2, dtype=getattr(params.cfg.DATA, 'XTYPE', 'rgbrgb'))
    return prv_image

def genConfig(seq_path, set_type):
    from pathlib import Path
    from lib.test.utils.fe240_io import load_sequence
    from lib.test.utils.dataset_paths import coesot_annotation
    if set_type == 'FE240':
        return load_sequence(seq_path)
    if set_type == 'COESOT':
        return load_sequence(seq_path, coesot_annotation(Path(seq_path)).name)
    raise ValueError('Unsupported dataset: {}'.format(set_type))


def prefetch_frames(paths, dtype):
    from concurrent.futures import ThreadPoolExecutor
    paths = list(paths)
    def read(i):
        return get_x_frame(*paths[i], dtype=dtype)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = {i: pool.submit(read, i) for i in range(min(2, len(paths)))}
        for i in range(len(paths)):
            image = pending.pop(i).result()
            if i + 2 < len(paths):
                pending[i + 2] = pool.submit(read, i + 2)
            yield i, paths[i], image

def run_sequence(seq_name, seq_home, dataset_name, yaml_name, num_gpu=1, epoch=60, debug=0, script_name='prompt'):
    event_base_dir=seq_home
    try:
        worker_name = multiprocessing.current_process().name
        worker_id = int(worker_name[worker_name.find('-') + 1:]) - 1
        gpu_id = worker_id % num_gpu
        torch.cuda.set_device(gpu_id)
    except:
        pass

    seq_txt = seq_name
    save_name = '{}'.format(yaml_name)
    save_path = os.environ.get('RESULTS_ROOT', './results') + f'/{dataset_name}/' + save_name + '/' + seq_txt + '.txt'
    save_folder = os.environ.get('RESULTS_ROOT', './results') + f'/{dataset_name}/' + save_name
    if not os.path.exists(save_folder):
        os.makedirs(save_folder, exist_ok=True)
    if os.path.exists(save_path):
        print(f'-1 {seq_name}')
        return

    if script_name == 'ostrack':
        params = rgbe_params.parameters('fe240')
        params.checkpoint = os.environ['CHECKPOINT']
        ostrack = OSTrack(params)
        tracker = OSTrack_RGBE(tracker=ostrack)

    seq_path = seq_home + seq_name
    print('——————————Process sequence: '+ seq_name +'——————————————')
    RGB_img_list, E_img_list, E_img_list1, E_img_list2, RGB_gt, absent_label = genConfig(seq_path, dataset_name)
    result = np.zeros_like(RGB_gt)
    first_present_idx = 0
    if absent_label[0] == 0:
        first_present_idx = absent_label.argmax()
        RGB_img_list = RGB_img_list[first_present_idx:]
        E_img_list = E_img_list[first_present_idx:]
        E_img_list1 = E_img_list1[first_present_idx:]
        E_img_list2 = E_img_list2[first_present_idx:]
        RGB_gt = RGB_gt[first_present_idx:]

    result[first_present_idx] = np.copy(RGB_gt[0])

    wall_start = time.perf_counter()
    toc = 0

    for frame_idx, (rgb_path, E_path, E_path1, E_path2), image in prefetch_frames(zip(RGB_img_list, E_img_list, E_img_list1, E_img_list2), getattr(params.cfg.DATA, 'XTYPE', 'rgbrgb')):
        tic = cv2.getTickCount()
        if frame_idx == 0:

            tracker.initialize(image, RGB_gt[0].tolist())
        elif frame_idx > 0:

            prv_image = None
            region, confidence = tracker.track(image, prv_image, E_path)
            result[frame_idx + first_present_idx] = np.array(region)
        if frame_idx % 100 == 0: print(seq_name, 'frame', frame_idx, '/', len(RGB_img_list), flush=True)
        toc += cv2.getTickCount() - tic
    toc = time.perf_counter() - wall_start
    np.savetxt(save_path, result, fmt='%.14f', delimiter=',')


    print('{} , fps:{}'.format(seq_name, frame_idx / toc))


class OSTrack_RGBE(object):
    def __init__(self, tracker):
        self.tracker = tracker

    def initialize(self, image, region):
        self.H, self.W, _ = image.shape
        gt_bbox_np = np.array(region).astype(np.float32)

        init_info = {'init_bbox': list(gt_bbox_np)}
        self.tracker.initialize(image, init_info)

    def track(self, img_RGB, prv_img, event_path):

        outputs = self.tracker.track(img_RGB, event_path)
        pred_bbox = outputs['target_bbox']
        pred_score = outputs['best_score']
        return pred_bbox, pred_score


if __name__ == "__main__":
    from pathlib import Path
    home=Path(os.environ['FE240_ROOT']) / 'test'
    seqs=(Path(__file__).resolve().parent/'splits/test.txt').read_text().splitlines()
    worker=int(sys.argv[1]); seqs=seqs[worker::2]
    print('FE240 TEST',len(seqs),seqs,flush=True)
    for seq in seqs:
        run_sequence(seq,str(home)+'/', 'FE240','coesot',script_name='ostrack')
    print('ALL_SEQUENCES_DONE',flush=True)
