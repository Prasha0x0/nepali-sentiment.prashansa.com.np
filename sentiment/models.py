import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

PAD_IDX = 0


class RecurrentClassifier(nn.Module):
    def __init__(
        self,
        cell,
        vocab_size,
        embed_dim,
        hidden_dim,
        num_labels,
        bidirectional=False,
        dropout=0.4,
    ):
        super().__init__()
        rnn_class = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.rnn = rnn_class(
            embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            hidden_dim * (2 if bidirectional else 1), num_labels
        )

    def forward(self, ids, lengths):
        embedded = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.rnn(packed)
        if isinstance(hidden, tuple):  # LSTM returns (hidden state, cell state)
            hidden = hidden[0]
        if self.rnn.bidirectional:
            features = torch.cat(
                [hidden[-2], hidden[-1]], dim=1
            )  # last forward + last backward state
        else:
            features = hidden[-1]
        return self.classifier(self.dropout(features))  # logits; sigmoid is in the loss


RNN_CONFIGS = {
    "RNN": {"cell": "RNN", "bidirectional": False},
    "LSTM": {"cell": "LSTM", "bidirectional": False},
    "Bi-LSTM": {"cell": "LSTM", "bidirectional": True},
    "GRU": {"cell": "GRU", "bidirectional": False},
}


def make_model(name, size):
    return RecurrentClassifier(
        **RNN_CONFIGS[name],
        vocab_size=size,
        embed_dim=128,
        hidden_dim=128,
        num_labels=3,
    )
