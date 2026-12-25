import torch
import torch.nn as nn

#The model class creation

class EmotionNet(nn.Module):
  def __init__(self, n_mfcc = 80, n_classes = 8):
    super().__init__()
    #Worker 1
    self.conv = nn.Sequential(
        nn.Conv1d(n_mfcc, 64, kernel_size = 5, padding = 2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(64, 128, kernel_size=5, padding=2),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )
    #Worker 2
    self.lstm = nn.LSTM(128, 128, batch_first = True, bidirectional = True)
    #Worker 3
    self.dropout = nn.Dropout(0.5)
    #Worker 4
    self.fc = nn.Linear(256,n_classes)
  def forward(self, x):
    x = self.conv(x)
    x = x.permute(0, 2, 1)
    out, _ = self.lstm(x)
    x = out.mean(dim = 1)
    x = self.dropout(x)
    return self.fc(x)

