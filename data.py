import pandas as pd
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    """
    Expected CSV format:
    seq_len, first_token, label, tokens_text, attention_mask_text,
    token_01 ... token_20,
    mask_01 ... mask_20
    """
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)

        self.token_cols = [f"token_{i:02d}" for i in range(1, 21)]
        self.mask_cols = [f"mask_{i:02d}" for i in range(1, 21)]

        self.tokens = self.df[self.token_cols].values
        self.masks = self.df[self.mask_cols].values
        self.labels = self.df["label"].values.astype("float32")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        x = torch.tensor(self.tokens[idx], dtype=torch.long)
        mask = torch.tensor(self.masks[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, mask, y
