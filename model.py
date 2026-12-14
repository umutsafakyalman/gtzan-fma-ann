"""Sıfırdan tasarlanmış evrişimli sinir ağı (CNN) — hazır/önceden eğitilmiş model KULLANILMAZ.

Girdi : (batch, 1, 128 mel bandı, 130 zaman adımı) log-mel spektrogram
Çıktı : (batch, sınıf_sayısı) logit

Mimari (GenreCNN):
    4 x ConvBlock  [Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> ReLU -> MaxPool 2x2 -> Dropout]
        kanal: 1 -> 32 -> 64 -> 128 -> 256,   boyut: 128x130 -> 64x65 -> 32x32 -> 16x16 -> 8x8
    Global Ortalama + Global Maksimum havuzlama (zaman/frekans üzerinde) -> 512
    Tam bağlı: 512 -> 256 -> sınıf_sayısı  (arada Dropout 0.5)

temporal="gru" ise havuzlamadan önce zaman ekseninde çift yönlü GRU çalışır (uzun girdi için):
    (256 kanal, 8 frekans, T) -> frekansta ortalama+maksimum -> T x 512 -> BiGRU(128) -> T x 256
    -> zamanda ortalama+maksimum -> 512
"""
import os

import torch
import torch.nn as nn

# AMD/ROCm: MIOpen'ın BatchNorm çekirdeği bazı kartlarda (RX 7700 XT, Windows ROCm 7.2)
# "miopenStatusUnknownError" ile çöküyor. Sadece BatchNorm'da MIOpen'ı kapatıyoruz; evrişimler
# MIOpen ile çalışmaya devam ediyor (tamamen kapatmaya göre ~3x hızlı).
# GENRE_MIOPEN=1 ile BatchNorm'da da MIOpen açılabilir.
_NATIVE_BN = bool(torch.version.hip) and os.environ.get("GENRE_MIOPEN") != "1"


class BatchNorm2d(nn.BatchNorm2d):
    def forward(self, x):
        if not _NATIVE_BN:
            return super().forward(x)
        prev = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        try:
            return super().forward(x)
        finally:
            torch.backends.cudnn.enabled = prev


class TimeGRU(nn.Module):
    """Çift yönlü GRU. ROCm'da MIOpen RNN yerine PyTorch'un kendi gerçekleştirimi kullanılır."""

    def __init__(self, c_in, hidden):
        super().__init__()
        self.gru = nn.GRU(c_in, hidden, batch_first=True, bidirectional=True)

    def forward(self, x):
        prev = torch.backends.cudnn.enabled
        if _NATIVE_BN:
            torch.backends.cudnn.enabled = False
        try:
            return self.gru(x)[0]
        finally:
            torch.backends.cudnn.enabled = prev


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.net(x)


class GenreCNN(nn.Module):
    def __init__(self, n_classes, base_channels=32, dropout=0.5, temporal="none"):
        super().__init__()
        c = base_channels
        self.temporal = temporal
        self.features = nn.Sequential(
            ConvBlock(1, c, 0.05),
            ConvBlock(c, 2 * c, 0.1),
            ConvBlock(2 * c, 4 * c, 0.15),
            ConvBlock(4 * c, 8 * c, 0.2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(16 * c, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )
        self._init_weights()
        if temporal == "gru":
            self.time_rnn = TimeGRU(16 * c, 4 * c)
        elif temporal != "none":
            raise ValueError(f"Bilinmeyen temporal: {temporal}")

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)                     # (B, 8c, 8, 8)
        if self.temporal == "gru":
            seq = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1).transpose(1, 2)  # (B, T, 16c)
            seq = self.time_rnn(seq)                                                # (B, T, 8c)
            return self.classifier(torch.cat([seq.mean(dim=1), seq.amax(dim=1)], dim=1))
        avg = x.mean(dim=(2, 3))                 # global ortalama havuzlama
        mx = x.amax(dim=(2, 3))                  # global maksimum havuzlama
        x = torch.cat([avg, mx], dim=1)          # (B, 16c)
        return self.classifier(x)


class ResBlock(nn.Module):
    """Artık (residual) blok: y = ReLU(F(x) + kısayol(x)). Uzamsal küçültmeyi MaxPool yapar."""

    def __init__(self, c_in, c_out, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.bn1 = BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = BatchNorm2d(c_out)
        self.drop = nn.Dropout2d(dropout)
        self.skip = (nn.Identity() if c_in == c_out else
                     nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), BatchNorm2d(c_out)))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.drop(torch.relu(out + self.skip(x)))


class GenreResNet(nn.Module):
    """Sıfırdan yazılmış artık bağlantılı CNN: 4 aşama x 2 ResBlock, sonda ortalama + maksimum havuz."""

    def __init__(self, n_classes, base_channels=48, dropout=0.5):
        super().__init__()
        c = base_channels
        stages, c_in = [], 1
        for c_out, p in zip((c, 2 * c, 4 * c, 8 * c), (0.05, 0.1, 0.15, 0.2)):
            stages += [ResBlock(c_in, c_out, p), ResBlock(c_out, c_out, p), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*stages)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(16 * c, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(256, n_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1))


def build_model(arch, n_classes, width, temporal="none"):
    """Kayıttaki/istenen mimariyi kurar: 'cnn' (GenreCNN) veya 'res' (GenreResNet)."""
    if arch == "res":
        return GenreResNet(n_classes, width)
    return GenreCNN(n_classes, width, temporal=temporal)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = GenreCNN(n_classes=10)
    print(m)
    print(f"Eğitilebilir parametre sayısı: {count_parameters(m):,}")
    print("Çıktı boyutu:", m(torch.randn(2, 1, 128, 130)).shape)
