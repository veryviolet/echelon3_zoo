import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms
import torchvision.transforms as trans
from collections import OrderedDict

from echelon3.nets.layers.cdc import Conv2d_Hori_Veri_Cross, Conv2d_Diag_Cross


class PatternMixer(nn.Module):

    def __init__(self, kernel_size, stride, theta, filters_in, filters_out):
        super(PatternMixer, self).__init__()

        self.hv = Conv2d_Hori_Veri_Cross(filters_in, filters_out//2, kernel_size=kernel_size, stride=stride,
                                         theta=theta)
        nn.init.xavier_uniform(self.hv.conv.weight)
        self.diag = Conv2d_Diag_Cross(filters_in, filters_out//2, kernel_size=kernel_size, stride=stride,
                                      theta=theta)
        nn.init.xavier_uniform(self.diag.conv.weight)

        self.activation = nn.PReLU()
        self.normer = nn.BatchNorm2d(filters_out)


    def forward(self, x):
        hv = self.hv(x)
        diag = self.diag(x)
        combined = torch.concat([hv, diag], dim=1)
        normed = self.normer(combined)
        res = self.activation(normed)

        return res

class PatternMixNet(nn.Module):

    def __init__(self,
                 kernel_size=5,
                 stride=2,
                 theta=0.85,
                 filters=(32, 64, 128, 256),
                 use_max_pooling=False,
                 dropout=0,
                 ):
        super(PatternMixNet, self).__init__()

        self.kernel_size = kernel_size

        filters = (3,) + filters

        self.patterns = nn.Sequential(OrderedDict((str(i),
            PatternMixer(filters_in=filters[i], filters_out=filters[i + 1], kernel_size=self.kernel_size, stride=stride,
                         theta=theta)) for i in range(len(filters)-1)))

        self.classifier = nn.Linear(in_features=filters[-1], out_features=2)
        nn.init.xavier_uniform(self.classifier.weight)
        self.pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))\
            if use_max_pooling else nn.AdaptiveAvgPool2d(output_size=(1, 1))

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        patterns = self.patterns(x)

        features = self.pool(patterns)

        features = torch.squeeze(torch.squeeze(features, dim=-1), dim=-1)

        logits = self.classifier(features)

        return logits


class PatternNet(nn.Module):

    def __init__(self,
                 kernel_size=5,
                 stride=2,
                 theta=0.85,
                 filters=(32, 64, 128, 256),
                 use_max_pooling=False,
                 dropout=0,
                 ):
        super(PatternNet, self).__init__()

        self.kernel_size = kernel_size

        filters = (3,) + filters

        self.patterns_hv = nn.Sequential(OrderedDict((str(i), nn.Sequential(
            Conv2d_Hori_Veri_Cross(filters[i], filters[i + 1], kernel_size=self.kernel_size, stride=stride,
                                   theta=theta),
            nn.BatchNorm2d(filters[i + 1]),
            nn.ReLU()
        )) for i in range(len(filters)-1)))

        self.patterns_diag = nn.Sequential(OrderedDict((str(i), nn.Sequential(
            Conv2d_Diag_Cross(filters[i], filters[i + 1], kernel_size=self.kernel_size, stride=stride,
                                   theta=theta),
            nn.BatchNorm2d(filters[i + 1]),
            nn.ReLU()
        )) for i in range(len(filters)-1)))

        self.classifier = nn.Linear(in_features=2*filters[-1], out_features=2)
        self.pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))\
            if use_max_pooling else nn.AdaptiveAvgPool2d(output_size=(1, 1))

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        hv = self.patterns_hv(x)
        diag = self.patterns_diag(x)

        combined = torch.concat([hv, diag], dim=1)

        features = self.pool(combined)

        features = torch.squeeze(torch.squeeze(features, dim=-1), dim=-1)

        features = self.dropout(features)

        logits = self.classifier(features)

        return logits




class PatternPlainNet(nn.Module):

    def __init__(self,
                 kernel_size=5,
                 stride=4,
                 theta=0.85
                 ):
        super(PatternPlainNet, self).__init__()

        self.kernel_size = kernel_size

        self.patterns_hv = nn.Sequential(
            Conv2d_Hori_Veri_Cross(3, 32, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(32, 64, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(64, 128, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(128, 256, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.patterns_diag = nn.Sequential(
            Conv2d_Diag_Cross(3, 32, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            Conv2d_Diag_Cross(32, 64, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            Conv2d_Diag_Cross(64, 128, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Conv2d_Diag_Cross(128, 256, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.classifier = nn.Linear(in_features=512, out_features=2)
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))


    def forward(self, x):
        hv = self.patterns_hv(x)
        diag = self.patterns_diag(x)

        combined = torch.concat([hv, diag], dim=1)

#        cshape = [int(s) for s in combined.shape[2:]]
#        features = F.avg_pool2d(combined, cshape)
        features = self.avgpool(combined)

        features = torch.squeeze(torch.squeeze(features, dim=-1), dim=-1)

        logits = self.classifier(features)

        return logits


class PatternSignalNet(nn.Module):

    def __init__(self,
                 kernel_size=5,
                 stride=4,
                 theta=0.85
                 ):
        super(PatternNet, self).__init__()

        self.positive_patterns_hv = nn.Sequential(
            Conv2d_Hori_Veri_Cross(3, 32, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(32, 64, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(64, 128, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(128, 256, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.positive_patterns_diag = nn.Sequential(
            Conv2d_Diag_Cross(3, 32, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            Conv2d_Diag_Cross(32, 64, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            Conv2d_Diag_Cross(64, 128, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Conv2d_Diag_Cross(128, 256, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.negative_patterns_hv = nn.Sequential(
            Conv2d_Hori_Veri_Cross(3, 32, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(32, 64, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(64, 128, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Conv2d_Hori_Veri_Cross(128, 256, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.negative_patterns_diag = nn.Sequential(
            Conv2d_Diag_Cross(3, 32, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            Conv2d_Diag_Cross(32, 64, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            Conv2d_Diag_Cross(64, 128, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Conv2d_Diag_Cross(128, 256, kernel_size=self.kernel_size, stride=stride, theta=theta),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

    def forward(self, x):
        pos_hv = self.positive_patterns_hv(x)
        pos_diag = self.positive_patterns_diag(x)
        neg_hv = self.negative_patterns_hv(x)
        neg_diag = self.negative_patterns_diag(x)

        pos = torch.concat([pos_hv, pos_diag], dim=1)
        neg = torch.concat([neg_hv, neg_diag], dim=1)

        pos_features = torch.squeeze(F.avg_pool2d(pos, kernel_size=pos.size()[2:]))
        neg_features = torch.squeeze(F.avg_pool2d(neg, kernel_size=neg.size()[2:]))

        pos_logit = torch.mean(pos_features, dim=-1, keepdim=True)
        neg_logit = torch.mean(neg_features, dim=-1, keepdim=True)

        x = torch.concat([pos_logit, neg_logit], dim=-1)
        return x

