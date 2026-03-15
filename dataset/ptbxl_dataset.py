import os
import ast
import wfdb
import torch
import pandas as pd
from torch.utils.data import Dataset


class PTBXLDataset(Dataset):

    def __init__(self, data_path, sampling_rate=100):

        self.data_path = data_path
        self.sampling_rate = sampling_rate

        self.meta = pd.read_csv(
            os.path.join(data_path, "ptbxl_database.csv")
        )

        self.meta.scp_codes = self.meta.scp_codes.apply(ast.literal_eval)

        self.files = self.meta.filename_lr.values

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        file = self.files[idx]

        record_path = os.path.join(self.data_path, file)

        signal, meta = wfdb.rdsamp(record_path)

        signal = torch.tensor(signal, dtype=torch.float32)

        return signal