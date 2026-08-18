import torch
from torch import nn

class TextClassifier(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_class):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_class)

    def forward(self, x):
        x = self.embedding(x)
        output, (hidden, cell) = self.lstm(x)
        hidden = hidden.squeeze(0)
        x = self.fc(hidden)
        return x