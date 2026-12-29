import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    def __init__(self, series, length=16, horizon=4, limit=3.0):
        self.series = torch.as_tensor(series).float()
        self.length = length
        self.horizon = horizon
        self.remove_jumps(limit)

    def remove_jumps(self, limit):
        mean, deviation = self.series.mean(), self.series.std()
        self.series.clamp_(mean - limit * deviation, mean + limit * deviation)

    def __len__(self):
        return len(self.series) - self.length - self.horizon + 1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        end = index + self.length
        window, target = self.series[index:end], self.series[end : end + self.horizon]
        mean, deviation = window.mean(), window.std()
        if deviation == 0:
            deviation = torch.ones(())
        window -= mean
        window /= deviation
        return window, (target - mean) / deviation
