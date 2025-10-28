import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Global constants from the lab handout
LABEL_MAP = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING",
}

# The 6 files we need to load for each sample
DATA_FILES = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


class UCIHARSignals(Dataset):
    """
    PyTorch Dataset for the UCI HAR raw signals.
    """
    def __init__(self, root_dir, split):
        self.root_dir = root_dir
        self.split = split
        self.data_dir = os.path.join(self.root_dir, self.split)
        self.signal_dir = os.path.join(self.data_dir, "Inertial Signals")

        # --- Load all 6 signal files ---
        all_signals = []
        for file_name in DATA_FILES:
            file_path = os.path.join(self.signal_dir, f"{file_name}_{self.split}.txt")
            # Load the file as a numpy array
            signal = np.loadtxt(file_path, dtype=np.float32)
            all_signals.append(signal)

        # --- Stack signals to create [N, C, L] tensor ---
        self.x = np.stack(all_signals, axis=1)

        # --- Normalize the data (per-channel) ---
        mean = np.mean(self.x, axis=(0, 2), keepdims=True)
        std = np.std(self.x, axis=(0, 2), keepdims=True)
        # Add a small epsilon to std to avoid division by zero
        self.x = (self.x - mean) / (std + 1e-6)

        # --- Load labels ---
        label_path = os.path.join(self.data_dir, f"y_{self.split}.txt")
        # Load labels and remap them from 1-6 to 0-5
        self.y = np.loadtxt(label_path, dtype=int) - 1

        self.n_samples = self.x.shape[0]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        # Get the data and label at the specified index
        x_sample = self.x[index]
        y_sample = self.y[index]
        y_name = LABEL_MAP[y_sample]

        # Convert numpy arrays to torch tensors
        return torch.tensor(x_sample), y_sample, y_name


if __name__ == "__main__":
    
    # this directory has to be in the same folder as task1.py, just dowload the dataset zip and extract this directory
    DATASET_ROOT = r"./UCI_HAR_Dataset"
    
    print("Loading training data...")
    train_dataset = UCIHARSignals(DATASET_ROOT, 'train')
    
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=32,
        shuffle=True
    )

    print(f"Successfully loaded train dataset with {len(train_dataset)} samples.")

    x_batch, y_batch, y_name_batch = next(iter(train_loader))

    print("\n--- Testing one batch ---")
    print(f"Batch x shape: {x_batch.shape}")
    print(f"Batch y shape: {y_batch.shape}")
    
    print("\n--- Testing one sample ---")
    print(f"First sample's x shape: {x_batch[0].shape}")
    print(f"First sample's y label (int): {y_batch[0]}")
    print(f"First sample's y label (str): {y_name_batch[0]}")
    # print(f"First sample's x data (first channel):\n {x_batch[0][0]}")