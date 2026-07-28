"""
EMG Dataset Processing Pipeline
===============================

Raw NinaPro recordings are converted into training samples using the
following pipeline:

    Raw NinaPro file (.pickle)
            │
            v
    Load recording
            │
            v
    Signal preprocessing
        - DC removal
        - Bandpass filtering
        - Resampling
        - Optional RMS rectification
            │
            v
    Sliding window extraction
        - Fixed window length
        - Configurable overlap
        - Discard windows crossing class transitions
            │
            v
    Sample metadata creation
        [file_idx, database, subject,
         repetition, start, end, class]
            │
            v
    Optional rest-class balancing
            │
            v
    PyTorch Dataset samples

At runtime:
    __getitem__ retrieves the corresponding EMG window from the cached
    signal and returns:

        x : EMG window (channels x time)
        y : gesture label (if supervised=True)

Notes
-----
- Signals can be cached in RAM to reduce dataloader latency.
- Dataset subsets can be selected dynamically without rebuilding
  the dataset.
"""


import math
import numpy as np
import os
import random
import pickle
import glob
from scipy import signal
from scipy.io import loadmat
import sys

import torch

import warnings
from tqdm import tqdm
from .utils import _reset_seed, _interpolate_nans

__all__ = ["EMGDataset"]


class EMGDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for loading and sampling EMG signals from NinaPro databases.

    Main responsibilities
    ---------------------
    1. Locate all preprocessed NinaPro `.pickle` files.
    2. Load and preprocess EMG signals.
    3. Extract sliding windows of EMG samples.
    4. Store sample metadata (indices) for fast retrieval.
    5. Optionally cache preprocessed signals in memory.

    Each extracted sample is represented as a row:

        [file_idx, database, subject, repetition, start, end, class]

    where:
        file_idx   : index of cached EMG file
        database   : NinaPro database id
        subject    : subject id
        repetition : repetition number
        start/end  : time indices of window
        class      : gesture class (0 = rest)

    The dataset can later be filtered by subject, repetition, class, etc.
    """
    
    def __init__(
        
        self,
        
        # path arguments
        dataroot: str,
        glob_pattern: str = "**/*.pickle",

        # selection arguments
        databases: list | str = "all",
        subjects: dict | list | str = "all",
        repetitions: str | list = "all",
        classes: str | list = "all",
        
        # preprocessing arguments
        bandpass_edges: list[int, int] = (20, 500),
        resampling_freq: float = 1000.0,
        rectify: bool = True,
        rms_rectification_window_length: int = 10,

        # sample extraction arguments
        window_length: int = 150,
        sliding_percentage: float = 0.2,
        balance_rest_class: bool = True,

        # other parameters
        supervised: bool = True,
        cached: bool = True,
        keep_only_forearm_channels: bool = False,
        split_upperarm_channels: bool = True,
        include_imu: bool = False,
        include_gaze: bool = False,
        verbose: bool = True,
        seed: int = None
    ):
        
        if dataroot[-1] == os.sep:
            dataroot = dataroot[:-1]

        self.dataroot = dataroot
        self.databases = databases
        self.subjects = subjects
        self.classes = classes
        self.repetitions = repetitions

        # updated if select_samples_from_loaded is calles
        self.curr_select = {
            'databases': databases,
            'subjects': subjects,
            'classes': classes,
            'repetitions': repetitions,
        }

        # preprocessing params
        self.bandpass_edges = bandpass_edges
        self.resampling_freq = resampling_freq
        self.rectify = rectify
        self.rms_rectification_window_length = rms_rectification_window_length

        # selection parms
        self.window_length = window_length 
        self.sliding_percentage = sliding_percentage
        self.balance_rest_class = balance_rest_class

        # others
        self.supervised = supervised
        self.cached = cached
        self.verbose = verbose
        self.keep_only_forearm_channels = keep_only_forearm_channels
        self.split_upperarm_channels = split_upperarm_channels
        self.include_imu = include_imu
        self.include_gaze = include_gaze
        self.seed = seed
        
        # identify all ninapro emg files within the dataroot file
        self.files = glob.glob(os.sep.join([dataroot, glob_pattern]), recursive=True)
        self.curr_files = []

        # build the dataset for the first time
        self.cached_emg = []
        self.load_samples = None
        self.curr_samples = None
        self._construct_dataset()

    def select_samples_from_loaded(
        self,
        databases: list | str = "all",
        subjects: dict | list | str = "all",
        repetitions: str | list = "all",
        classes: str | list = "all",
    ):
        """
        Filter samples from the already loaded dataset.

        This avoids reloading and preprocessing signals.
        Instead, a boolean mask is applied on `load_samples`.
        """

        # mask database
        if databases == "all":
            mask_db = np.ones(self.load_samples.shape[0], dtype = np.bool)
        else:
            mask_db = np.isin(self.load_samples[:,1], databases)

        # mask repetitions
        if repetitions == "all":
            mask_rep = np.ones(self.load_samples.shape[0], dtype = np.bool)
        else:
            mask_rep = np.isin(self.load_samples[:,3], repetitions)

        # mask classes
        if classes == "all":
            mask_cls = np.ones(self.load_samples.shape[0], dtype = np.bool)
        else:
            mask_cls = np.isin(self.load_samples[:,6], classes)

        # mask subjects
        if subjects == "all":
            mask_sub = np.ones(self.load_samples.shape[0], dtype = np.bool)
        elif isinstance(subjects, dict):
            mask_sub = np.zeros(self.load_samples.shape[0], dtype = np.bool)
            for i in subjects.keys():
                sub_to_add = np.logical_and(
                    np.isin(self.load_samples[:,1], i),
                    np.isin(self.load_samples[:,2], subjects[i])
                )
                mask_sub = np.logical_or(mask_sub, sub_to_add)        
        else:
            mask_sub = np.isin(self.load_samples[:,2], subjects)

        final_mask = np.logical_and.reduce([mask_db, mask_sub, mask_rep, mask_cls])

        # update mask
        self.curr_samples = self.load_samples[final_mask]

        # optionally rebalance rest class
        if self.balance_rest_class:
            self._balance_curr_samples()
        
        self.databases = databases
        self.subjects = subjects
        self.classes = classes
        self.repetitions = repetitions
        
        
    def _construct_dataset(self):
        """
        Build the dataset.

        Workflow:
        ---------
        1. Identify EMG files matching database/subject filters
        2. Load each file
        3. Preprocess the EMG signal
        4. Cache the signal (optional)
        5. Extract sliding window samples
        6. Balance rest samples (optional)
        """
        # 1) select databases and subjects to include
        self.curr_files = []
        if self.databases == "all" and self.subjects != "all":
            self.curr_files = copy.deepcopy(self.files)
        else:
            database_and_subject = [i.split(os.sep)[-2] for i in self.files]
            database = [int(i.split('_')[0][2:]) for i in database_and_subject]
            subject = [int(i.split('_')[1][1:]) for i in database_and_subject]
            for i, f in enumerate(self.files):
                if self._check_database_and_subject(f, database[i], subject[i]):
                    self.curr_files.append(f)
        
        database_and_subject = [i.split(os.sep)[-2] for i in self.curr_files]
        database = [int(i.split('_')[0][2:]) for i in database_and_subject]
        subject = [int(i.split('_')[1][1:]) for i in database_and_subject]
                    
        # for every file to include
        # 1. Load the file
        # 2. Preprocess the file
        # 3. Cache the file if set to true
        # 4. Include samples info in a dedicated array
        if self.verbose:
            iterator = tqdm(
                enumerate(self.curr_files),
                desc='creating dataset: ',
                total = len(self.curr_files),
                unit = 'files',
                file=sys.stdout,
                bar_format="{desc}{percentage:3.0f}%|{bar:15}| {n_fmt}/{total_fmt}"
                           " [{rate_fmt}{postfix}]"
            )
        else:
            iterator = enumerate(self.curr_files)
            
        for i, f in iterator:
            data = self._load_emg(f)
            data = self._preprocess_emg(
                data,
                fs = 1926.0 if database[i] == 10 else 2000.0,
                filename = f
            )
            if self.cached:
                self.cached_emg.append(data)
                
            self._extract_samples(data, i, database[i], subject[i])

        # balance the zero class further after samples extraction and selection
        if self.balance_rest_class:
            self._balance_curr_samples()

        return None

        
    def _extract_samples(self, data, retrieval_idx, database, subject):
        """
        Extract sliding-window samples from one EMG recording.

        Windows are kept only if the entire segment belongs to the
        same class (i.e. class transitions are excluded).
        """

        emg = data['emg']

        # sliding window parameters
        overlapint = self.window_length - round(self.window_length * self.sliding_percentage)
        slidingint = self.window_length - overlapint

        # approximate number of windows
        if self.sliding_percentage == 0:
            N = emg.shape[-1] // (self.window_length)
        else:
            L = emg.shape[-1]
            N = (L - overlapint) // (self.window_length - overlapint)
            R = (overlapint - self.window_length) * N
            N += (L + R) / self.window_length

        total_samples = int(N)
        
        # for now allocate every sample using a window slider
        # at this stage we exclude only class transitions
        # meaning windows with more than one class
        #
        # note that when a class switch from zero to a hand gesture
        # the slider will be moved to the gesture starting point
        # identified with the restimulus class
        rep = data['rerepetition']
        cls = data['restimulus']
        curr_sample = np.zeros((total_samples, 7)).astype(np.int32)
        smpl_idx = 0
        curr_idx = 0
        while (curr_idx + self.window_length) < emg.shape[-1]:
            # if the segments include time steps of the same class
            # simply include the element in the list of samples
            # otherwise jump to the next class
            if cls[curr_idx] == cls[curr_idx+self.window_length-1]:
                curr_sample[smpl_idx] = [
                    retrieval_idx,
                    database,
                    subject,
                    rep[curr_idx].item(),
                    curr_idx,
                    curr_idx+self.window_length,
                    cls[curr_idx]
                ]
                smpl_idx += 1
                curr_idx += slidingint
            else:
                segment = cls[curr_idx : curr_idx + self.window_length]
                curr_idx += np.nonzero(np.diff(segment))[0].item() + 1
                    

        # remove extra rows
        curr_sample = curr_sample[:smpl_idx]      

        # now balance the zero class
        if self.balance_rest_class:
            curr_sample = self._balance_curr_samples(curr_sample)

        # update loaded samples
        if self.load_samples is None:
            self.load_samples = np.copy(curr_sample)
        else:
            self.load_samples = np.vstack([self.load_samples, np.copy(curr_sample)])
        
        # update current samples based on class and repetition
        curr_sample = self._select_class_and_repetition(curr_sample)

        # if after selection only rest samples remain, return
        if np.all(np.unique(curr_sample[:,-1], return_counts=False) == 0):
            return
            
        if self.curr_samples is None:
            self.curr_samples = np.copy(curr_sample)
        else:
            self.curr_samples = np.vstack([self.curr_samples, np.copy(curr_sample)])

    
    def _balance_curr_samples(
        self,
        curr_samples=None,
        margin_ratio=0.05,
        allowed_overlapping = 0.35
    ):
        """
        Balance dataset by undersampling rest (class 0).

        Strategy
        --------
        1. Keep all gesture samples.
        2. Split rest windows into contiguous segments.
        3. Remove margins near gesture transitions.
        4. Select evenly spaced windows per segment.
        """

        return_curr_sample = True
        if curr_samples is None:
            curr_samples = self.curr_samples
            return_curr_sample = False
    
        data = curr_samples
        labels = data[:, -1]
        starts = data[:, 4]
        ends = data[:, 5]
    
        indices = np.arange(len(labels))
    
        # ---------------------------------------------------
        # 1. Keep all exercise samples
        # ---------------------------------------------------
        exercise_mask = labels > 0
        exercise_indices = indices[exercise_mask]
    
        # Compute target number of rest samples
        values, counts = np.unique(labels[exercise_mask], return_counts=True)
        #mean_per_class = int(np.mean(counts))
        mean_per_class = int(np.max(counts))
        
        # ---------------------------------------------------
        # 2. Identify contiguous rest segments
        # ---------------------------------------------------
        zero_indices = indices[labels == 0]

        if len(zero_indices) == 0:
            return  # no rest samples to process
    
        splits = np.where(np.diff(zero_indices) != 1)[0] + 1
        zero_segments = np.split(zero_indices, splits)
    
        n_segments = len(zero_segments)
        if n_segments == 0:
            return
    
        # Equal rest samples per segment
        n_per_segment = max(1, mean_per_class // n_segments)
    
        selected_zero_indices = []
    
        # ---------------------------------------------------
        # 3. Process each rest segment
        # ---------------------------------------------------
        allowed_overlapping_steps = int(self.window_length*allowed_overlapping)
        for segment in zero_segments:

            # considering a 20% margin, at least 5 samples are needed
            if len(segment) < 5:
                continue
    
            # ---- Remove margins ----
            margin = int(len(segment) * margin_ratio)
            middle = segment[margin: len(segment) - margin]
    
            if len(middle) == 0:
                continue
    
            # Ensure sorted by start time (safety)
            middle = middle[np.argsort(starts[middle])]
    
            # ---- Extract non-overlapping windows (greedy) ----
            non_overlap = []
            last_end = -np.inf
    
            for idx in middle:
                if starts[idx] >= (last_end - allowed_overlapping_steps):
                    non_overlap.append(idx)
                    last_end = ends[idx]
    
            non_overlap = np.array(non_overlap, dtype=int)

            # print('segment length:', len(segment))
            # print('middle length:', len(middle))
            # print('non overlapping middle length: ', len(non_overlap))
    
            if len(non_overlap) == 0:
                continue
    
            # ---- Equally spaced selection ----
            n_select = min(n_per_segment, len(non_overlap))
    
            if len(non_overlap) > n_select:
                lin_idx = np.linspace(
                    0,
                    len(non_overlap) - 1,
                    n_select
                )
                lin_idx = np.round(lin_idx).astype(int)
                chosen = non_overlap[lin_idx]
            else:
                chosen = non_overlap
    
            selected_zero_indices.append(chosen)
    
        # ---------------------------------------------------
        # 4. Merge exercise + selected rest
        # ---------------------------------------------------
        if len(selected_zero_indices) > 0:
            selected_zero_indices = np.concatenate(selected_zero_indices)
        else:
            selected_zero_indices = np.array([], dtype=int)
    
        final_indices = np.concatenate([exercise_indices, selected_zero_indices])
        final_indices = np.sort(final_indices)

        if return_curr_sample:
            return curr_samples[final_indices]
        else:
            self.curr_samples = curr_samples[final_indices]

    
    def _select_class_and_repetition(self, curr_sample: np.ndarray) -> np.ndarray:
        if self.classes == 'all':
            if self.repetitions == 'all':
                return curr_sample
            else:
                return curr_sample[np.isin(curr_sample[:,3], self.repetitions)]
        else:
            class_idx = np.isin(curr_sample[:,-1], self.classes)
            if self.repetitions == 'all':
                return curr_sample[class_idx]
            else:
                rep_idx = np.isin(curr_sample[:,3], self.repetitions)
                tot_idx = np.logical_and(class_idx, rep_idx)
                return curr_sample[tot_idx]
        

    def _check_database_and_subject(self, filename: str, database: int, subject: int):
        """
        check if an emg file can be included or not.
        Note that:
        database to include are passed with:
            - 'all'
            - list of integers
        subjects to include are passed with:
            - 'all'
            - list of integers. In this case the same subjects are selected in every database
            - a dict with keys the database number and values the list of subject
              to include for the specific database
        """
        if self.databases != "all":
            if database not in self.databases:
                return False
            
        if self.subjects == 'all':
            return True
        elif isinstance(self.subjects, dict):
            if subject in self.subjects[database]:
                return True
        elif subject in self.subjects:
            return True
        else:
            return False

            
    def _load_emg(self, emgpath: str):
        with open(emgpath, 'rb') as f:
            data = pickle.load(f)
        return data

    
    def _preprocess_emg(self, data, fs: float = 2000.0, filename: str = None):
        """
        Preprocess a raw EMG recording.

        The preprocessing pipeline standardizes EMG signals across NinaPro
        databases and prepares them for sliding-window sample extraction.

        Processing steps
        ----------------
        1. Database-specific fixes
            - Rename inconsistent keys (DB10)
            - Correct scaling issues (DB4)
            - Adjust class numbering for exercises

        2. Signal normalization
            - Transpose to (channels x time)
            - Convert units from volts → millivolts
            - Remove DC offset (per-channel mean subtraction)

        3. Bandpass filtering
            - 2nd-order Butterworth filter
            - Frequency range defined by `bandpass_edges`

        4. Resampling
            - Signals are resampled to `resampling_freq`
            - `resample_poly` is used when integer ratios are possible
            - otherwise `scipy.signal.resample` is used

        5. Rectification (optional)
            - RMS envelope computed using a sliding window
            - Window length = `rms_rectification_window_length`

        6. Label alignment
            - `restimulus` and `rerepetition` are resampled to match the
            new signal length.

        Parameters
        ----------
        data : dict
            Raw NinaPro recording loaded from a `.pickle` file.

        fs : float
            Original sampling frequency of the recording.

        filename : str, optional
            Used to detect database-specific corrections.

        Returns
        -------
        dict
            Preprocessed recording containing:
                'emg' : torch.Tensor (channels x time)
                'restimulus' : gesture labels
                'rerepetition' : repetition identifiers
        """

        # rename some keys for DB 10
        if 'regrasp' in data.keys():
            data["restimulus"] = data.pop("regrasp")
        if 'reobjectrepetition' in data.keys():  
            data['rerepetition'] = data.pop('reobjectrepetition')

        # adjust class values fod DB 4
        if filename is not None:
            if 'DB_4' in filename or 'DB4' in filename:
                data['emg'] = data['emg'] / 1e7 # correct values
                exercise = int(filename.split(os.sep)[-1].split('_')[1][1])
                if exercise == 1:
                    data['restimulus'][data['restimulus'] != 0] += 41
                else:
                    data['restimulus'][data['restimulus'] != 0] -= 12

        # extracting and transpose in Channel x Time
        emg = data['emg'].T
        emg = emg * 1000 # switch from V to mV
        emg = emg - emg.mean(axis=1).reshape(emg.shape[0], 1)
        
        # filter the signal with a 2-order butter bandpass
        # no need to filter at 50 Hz. Raw signal were already
        # cleaned with a hampel filter
        b, a = signal.butter(2, self.bandpass_edges, 'bandpass', fs=fs)
        emg_filt = signal.filtfilt(b, a, emg)
        
        # resample the signal
        # if the new frequency is a multiple of the original,
        # we apply resample_poly otherwise we apply resample
        # this is to handle the DB10, which has a sampling rate of 1926 Hz
        if self.resampling_freq != fs:
            if (
                np.mod(fs/self.resampling_freq, 1) == 0
                or np.mod(self.resampling_freq/fs, 1) == 0
            ):
                if self.resampling_freq > fs:
                    up, down = self.resampling_freq/fs, 1.0
                else:
                    up, down = 1.0, fs/self.resampling_freq
                emg_filt_res = signal.resample_poly(emg_filt, up=up, down=down, axis=-1)
            else:
                # for DB10 initially we uses signal.resample
                # However, this is too slow so we switch to signal_poly
                # The if is kept keep trace of that 
                # new_t = np.linspace(0, emg.shape[-1]-1, math.ceil(emg.shape[-1]/(fs/self.resampling_freq)))
                # emg_filt_res = signal.resample(emg_filt, len(new_t), axis=-1)
                ratio_up, ratio_down = int(self.resampling_freq), int(fs)
                common = math.gcd(ratio_up, ratio_down)
                up, down = ratio_up // common , ratio_down // common
                emg_filt_res = signal.resample_poly(emg_filt, up=up, down=down, axis=-1)
        else:
            emg_filt_res = emg_filt
        
        # rms rectification
        if self.rectify:
            window = np.ones(self.rms_rectification_window_length)
            window /=self.rms_rectification_window_length
            emg_filt_res_rms = np.vstack(
                [np.sqrt(np.convolve(emg_filt_res[i]**2, window, mode="same"))
                 for i in range(emg_filt_res.shape[0])]
            )
        else:
            emg_filt_res_rms = emg_filt_res

        # resample also classes, restimulus 
        new_t = np.linspace(0, emg.shape[-1]-1, emg_filt_res.shape[1])
        new_t = np.round(new_t).astype(np.int32)
        data_keys = list(data.keys())
        for key in data_keys:
            if key == 'emg':
                try:
                    data[key] = torch.from_numpy(emg_filt_res_rms).to(dtype=torch.float32)
                except Exception:
                    data[key] = torch.from_numpy(emg_filt_res_rms.astype(np.float64)).to(dtype=torch.float32)
            elif key in ['restimulus', 'rerepetition']:
                if data[key].shape[-1] < emg.shape[1]:
                    data[key] = np.pad(
                        data[key],
                        (0, emg.shape[-1]-data[key].shape[-1]),
                        'constant',
                        constant_values=(0, 0)
                    )
                elif data[key].shape[-1] > emg.shape[1]:
                    data[key] = data[key][:emg.shape[-1]]
                data[key] = torch.from_numpy(data[key][new_t])
            elif key in ['acc', 'tobiiacc', 'gazepoint3D', 'gazepoint']: # added acc and gaze data
                acc = data[key].T

                if key == 'tobiiacc':
                    acc /= 10
                if key == 'gazepoint3D':
                    acc = _interpolate_nans(acc)
                    acc = np.sign(acc) * np.log1p(np.abs(acc))
                if key == 'gazepoint':
                    acc = _interpolate_nans(acc)
                    acc /= 10

                if self.resampling_freq != fs:
                    # if (
                    #     np.mod(fs/self.resampling_freq, 1) == 0
                    #     or np.mod(self.resampling_freq/fs, 1) == 0
                    # ):
                    #     acc_res = signal.resample_poly(acc, up=up, down=down, axis=-1)
                    # else:
                    #     #acc_res = signal.resample(acc, len(new_t), axis=-1)
                    acc_res = signal.resample_poly(acc, up=up, down=down, axis=-1)
                else:
                    acc_res = acc
                data[key] = torch.from_numpy(acc_res).to(dtype=torch.float32)
            else:
                data.pop(key, None)

        return data
    

    def __len__(self):
        return self.curr_samples.shape[0]

    def __getitem__(self, idx):
        """
        Retrieve one EMG sample window.

        Returns
        -------
        x : Tensor or tuple
            EMG window (channels x time).
        y : int (optional)
            Gesture label if `supervised=True`.
        """
        sample_idx = self.curr_samples[idx]
        
        if self.cached:
            x = self.cached_emg[sample_idx[0]]['emg'][:,sample_idx[4]:sample_idx[5]]
        else:
            # drastically slower. Should never be used unless you don't have RAM
            data = self._load_emg(self.curr_files[sample_idx[0]])
            data = self._preprocess_emg(data)
            x = data['emg'][:,sample_idx[4]:sample_idx[5]]

        if self.keep_only_forearm_channels:
            x = x[:8]
        elif self.split_upperarm_channels:
            x = [x[:8], x[8:]]
        
        if self.include_imu:
            acc = self.cached_emg[sample_idx[0]]['acc'][:,sample_idx[4]:sample_idx[5]]
            if self.split_upperarm_channels:
                x = [x[0], x[1], acc]
            else:
                x = [x, acc]
        
        if self.include_gaze:
            gaze = self.cached_emg[sample_idx[0]]['gazepoint'][:,sample_idx[4]:sample_idx[5]]
            if isinstance(x, list):
                x.append(gaze)
            else:
                x = [x, gaze]

        if self.supervised:
            y = sample_idx[-1]
            return x, y
        else:
            return x

