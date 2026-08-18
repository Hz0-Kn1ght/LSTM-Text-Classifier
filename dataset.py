import torch
from torch.utils.data import Dataset

class TextDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = self.texts[index]
        label = self.labels[index]

        text = self.tokenizer.encode(text)

        return torch.tensor(text), torch.tensor(label)