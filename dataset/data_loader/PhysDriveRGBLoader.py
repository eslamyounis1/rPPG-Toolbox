"""The RGB video dataloader for PhysDrive unsupervised experiments.

This loader reads the public PhysDrive layout:
    subject/session/Video/RGB.mp4
    subject/session/Label/BVP.mat
"""

import glob
import os

import cv2
import numpy as np
import scipy.io as sio

from dataset.data_loader.BaseLoader import BaseLoader


class PhysDriveRGBLoader(BaseLoader):
    """Data loader for PhysDrive RGB.mp4 videos."""

    def __init__(self, name, data_path, config_data, device=None):
        """Initializes a PhysDrive RGB dataloader.

        Args:
            data_path: Path to the folder containing PhysDrive subject folders.
                Expected structure:
                    PhysDrive(Publication)/
                    |-- CFW1/
                    |   |-- BT/
                    |   |   |-- Video/RGB.mp4
                    |   |   |-- Label/BVP.mat
            config_data: Data settings from config.py.
        """
        super().__init__(name, data_path, config_data, device)

    def get_raw_data(self, data_path):
        """Returns PhysDrive session directories under the given path."""
        subject_dirs = [
            path for path in glob.glob(os.path.join(data_path, "*"))
            if os.path.isdir(path) and not os.path.basename(path).startswith(".")
        ]
        print(f"Found {len(subject_dirs)} subject directories")

        data_dirs = []
        subject_id_map = {}

        for subject_dir in sorted(subject_dirs):
            subject_name = os.path.basename(subject_dir)
            if subject_name == "processed":
                continue
            if subject_name not in subject_id_map:
                subject_id_map[subject_name] = len(subject_id_map) + 1

            session_dirs = [
                path for path in glob.glob(os.path.join(subject_dir, "*"))
                if os.path.isdir(path) and not os.path.basename(path).startswith(".")
            ]
            for session_dir in sorted(session_dirs):
                session_name = os.path.basename(session_dir)
                unique_id = f"{subject_name}_{session_name}"
                data_dirs.append({
                    "index": unique_id,
                    "path": session_dir,
                    "subject": subject_id_map[subject_name],
                })

        return data_dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subject-disjoint subset of data_dirs."""
        if begin == 0 and end == 1:
            return data_dirs

        data_info = {}
        for data in data_dirs:
            subject = data["subject"]
            if subject not in data_info:
                data_info[subject] = []
            data_info[subject].append(data)

        subj_list = sorted(data_info.keys())
        num_subjs = len(subj_list)
        subj_range = range(int(begin * num_subjs), int(end * num_subjs))

        data_dirs_new = []
        for i in subj_range:
            data_dirs_new += data_info[subj_list[i]]

        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        """Reads RGB.mp4 and BVP.mat, preprocesses them, and saves cached clips."""
        session_info = data_dirs[i]
        session_path = session_info["path"]
        saved_filename = session_info["index"]

        rgb_video_path = os.path.join(session_path, "Video", "RGB.mp4")
        bvp_path = os.path.join(session_path, "Label", "BVP.mat")

        if not os.path.isfile(rgb_video_path):
            raise FileNotFoundError(f"RGB video missing: {rgb_video_path}")
        if not os.path.isfile(bvp_path):
            raise FileNotFoundError(f"BVP.mat missing: {bvp_path}")

        if "None" in config_preprocess.DATA_AUG:
            frames = self.read_video(rgb_video_path)
        elif "Motion" in config_preprocess.DATA_AUG:
            npy_files = glob.glob(os.path.join(session_path, "*.npy"))
            if not npy_files:
                raise FileNotFoundError(f"No .npy files in {session_path}")
            frames = self.read_npy_video(npy_files)
        else:
            raise ValueError(f"Unsupported DATA_AUG: {config_preprocess.DATA_AUG}")

        if frames.size == 0:
            raise ValueError(f"Empty frames: {rgb_video_path}")

        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        else:
            bvps = self.read_wave(bvp_path)
            if bvps.size == 0:
                raise ValueError(f"Empty BVP: {bvp_path}")

        target_length = frames.shape[0]
        bvps = BaseLoader.resample_ppg(bvps, target_length)
        if len(bvps) != target_length:
            raise ValueError(f"Resampling failed: BVP {len(bvps)} vs frames {target_length}")

        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

    @staticmethod
    def read_video(video_file):
        """Reads an RGB.mp4 video and returns frames as (T, H, W, 3) RGB."""
        vid_obj = cv2.VideoCapture(video_file)
        success, frame = vid_obj.read()
        frames = []

        while success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            success, frame = vid_obj.read()

        vid_obj.release()
        return np.asarray(frames)

    @staticmethod
    def read_wave(bvp_file):
        """Reads a PhysDrive BVP.mat signal."""
        waves = sio.loadmat(bvp_file)["BVP"].flatten()
        return np.asarray(waves)
