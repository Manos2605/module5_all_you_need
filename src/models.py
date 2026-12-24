import torch
import torch.nn as nn


class SessionRNN(nn.Module):
    # Modèle récurrent simple pour la recommandation par session.
    def __init__(self, num_items, embed_dim=32, hidden_dim=64, rnn_type="GRU"):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        if rnn_type == "LSTM":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        else:
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_items + 1)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.rnn(emb)
        last_out = out[:, -1, :]
        logits = self.fc(last_out)
        return logits


class DemandLSTM(nn.Module):
    # Modèle LSTM simple pour la prévision de demande.
    def __init__(self, input_size=1, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
