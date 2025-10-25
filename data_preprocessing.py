import wfdb
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import os
import argparse
from scipy.signal import resample
import random

# ------------------ Argument parser ------------------
parser = argparse.ArgumentParser(description="MIT-BIH ECG Beat Classification Preprocessing")
parser.add_argument('--mitdb_dir', type=str, required=True, default='D:\Sarvadnya\IITB_NEW\Semister_7\DSP\Sinc_codes\data',
                    help='Path to MIT-BIH Arrhythmia Database folder')
parser.add_argument('--resample_fs', type=int, default=100,
                    help='Target sampling frequency (Hz)')
args = parser.parse_args()

mitdb_dir = args.mitdb_dir
target_fs = args.resample_fs

# ------------------ Recordings ------------------
all_recordings = [str(i) for i in range(101, 249)]
paced_removed = ['102', '104', '107', '217']
recordings = [r for r in all_recordings if r not in paced_removed]

# ------------------ AAMI mapping ------------------
MITBIH_to_AAMI = {
    'N': ['N', 'L', 'R', 'e', 'j'],
    'S': ['A', 'a', 'J', 'S'],
    'V': ['V', 'E'],
    'F': ['F'],
    'Q': ['/', 'f', 'Q']
}

def map_to_AAMI(symbol):
    for cls, symbols in MITBIH_to_AAMI.items():
        if symbol in symbols:
            return cls
    return 'Q'

# ------------------ Load signals and extract beat segments ------------------
all_beats = []
all_labels = []

for rec in recordings:
    record_path = os.path.join(mitdb_dir, rec)
    try:
        record = wfdb.rdrecord(record_path)
        signal = record.p_signal[:, 0]  # first channel only
        fs = record.fs
        annotation = wfdb.rdann(record_path, 'atr')
        
        # Resample to target frequency
        num_samples = int(len(signal) * target_fs / fs)
        signal_resampled = resample(signal, num_samples)
        resample_factor = len(signal_resampled) / len(signal)
        
        # Extract beat segments
        for idx, symbol in zip(annotation.sample, annotation.symbol):
            aami_class = map_to_AAMI(symbol)
            # if aami_class == 'Q':  # skip unknown/paced
            #     continue
            
            r_idx = int(idx * resample_factor)
            pre_samples = int(0.15 * target_fs)  # 150 ms
            post_samples = int(0.5 * target_fs)  # 500 ms
            start = max(r_idx - pre_samples, 0)
            end = min(r_idx + post_samples, len(signal_resampled))
            
            segment = signal_resampled[start:end]
            
            # Normalize segment
            segment = (segment - np.mean(segment)) / np.std(segment)
            
            all_beats.append(segment)
            all_labels.append(aami_class)
            
    except Exception as e:
        print(f"Error processing {rec}: {e}")

# ------------------ Summary before augmentation ------------------
print("Original class distribution:", Counter(all_labels))
print("Total beats collected:", len(all_labels))

# ------------------ Data augmentation ------------------
# Target counts from paper
target_counts = {'N': 45048, 'S': 41705, 'V': 24528, 'F': 24060, 'Q': 600}

# Group beats by class
beats_by_class = defaultdict(list)
for seg, lbl in zip(all_beats, all_labels):
    beats_by_class[lbl].append(seg)

augmented_beats = []
augmented_labels = []

for cls, segments in beats_by_class.items():
    current_count = len(segments)
    target_count = target_counts.get(cls, current_count)
    
    if current_count < target_count:  # upsample
        while len(segments) < target_count:
            seg = random.choice(segments)
            shift = random.randint(-5, 5)  # shift segment left/right for augmentation
            seg_shifted = np.roll(seg, shift)
            segments.append(seg_shifted)
    elif current_count > target_count:  # downsample
        segments = random.sample(segments, target_count)
    
    augmented_beats.extend(segments)
    augmented_labels.extend([cls]*len(segments))

print("After augmentation class distribution:", Counter(augmented_labels))

# ------------------ Convert to arrays ------------------
X = np.array(augmented_beats, dtype=object)  # variable length segments
y = np.array(augmented_labels)
