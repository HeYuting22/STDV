import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class DilatedConvNet(nn.Module):
    def __init__(self, in_channels=21, out_channels=1, num_layers=3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers

        dilation_rates = [1, 2, 4, 8, 16][:num_layers]
        paddings = [rate for rate in dilation_rates]

        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation)
            for padding, dilation in zip(paddings, dilation_rates)
        ])

        if num_layers > 1:
            self.local_agg = nn.Sequential(
                nn.Conv2d(out_channels * num_layers, out_channels * num_layers, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels * num_layers),
                nn.ReLU(inplace=True),
            )
        else:
            self.local_agg = None

    def forward(self, x):
        b, c, h, w = x.size()
        x_1d = x.view(b, c, -1)

        outputs = []
        cum_sum = 0
        for i, conv in enumerate(self.convs):
            if i == 0:
                out = F.relu(conv(x_1d))
            else:
                out = F.relu(conv(x_1d + cum_sum))
            outputs.append(out)
            cum_sum = cum_sum + out if i > 0 else out

        out_1d = torch.cat(outputs, dim=1)
        out_2d = out_1d.view(b, self.out_channels * self.num_layers, h, w)

        if self.num_layers > 1:
            out = self.local_agg(out_2d)
        else:
            out = out_2d

        return out
