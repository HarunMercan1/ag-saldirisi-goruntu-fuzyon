"""CNN kollari ve fuzyon modelleri."""
import torch
import torch.nn as nn

KANAL = {"rgb": 3, "gaf": 1, "rp": 1}


class CNNKol(nn.Module):
    """Conv-ReLU-Pool x2 -> Flatten -> 32 boyutlu ozellik vektoru."""

    def __init__(self, c):
        super().__init__()
        self.ag = nn.Sequential(
            nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x16x16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x8x8
            nn.Flatten(), nn.Linear(32 * 8 * 8, 32), nn.ReLU())

    def forward(self, x):
        return self.ag(x)


class Model(nn.Module):
    """kollar: ornegin ["rgb"] veya ["rgb","gaf","rp"]
    fuzyon: "tek" | "concat" | "esit" | "adaptif". Cikti ham logittir."""

    def __init__(self, kollar, fuzyon, sinif):
        super().__init__()
        self.kollar, self.fuzyon = kollar, fuzyon
        k = len(kollar)
        self.cnn = nn.ModuleDict({a: CNNKol(KANAL[a]) for a in kollar})
        if fuzyon == "adaptif":   # her ornek icin agirlik ureten kucuk ag
            self.kapi = nn.Sequential(nn.Linear(32 * k, 32), nn.ReLU(), nn.Linear(32, k))
        self.cikis = nn.Linear(32 * k if fuzyon == "concat" else 32, sinif)

    def forward(self, girdi):
        v = torch.stack([self.cnn[a](girdi[a]) for a in self.kollar], 1)  # (B, k, 32)
        w = None
        if self.fuzyon == "adaptif":
            w = torch.softmax(self.kapi(v.flatten(1)), 1)                 # toplam = 1
            z = (w[:, :, None] * v).sum(1)
        elif self.fuzyon == "concat":
            z = v.flatten(1)
        else:                                                             # esit / tek
            z = v.mean(1)
        return self.cikis(z), w


UC = ["rgb", "gaf", "rp"]
DENEYLER = {
    "RGB + CNN": (["rgb"], "tek"),
    "GAF + CNN": (["gaf"], "tek"),
    "RP + CNN": (["rp"], "tek"),
    "Concatenation Fusion": (UC, "concat"),
    "Equal Weight Fusion": (UC, "esit"),
    "Adaptive Fusion": (UC, "adaptif"),
    "Adaptif RGB+GAF": (["rgb", "gaf"], "adaptif"),
    "Adaptif RGB+RP": (["rgb", "rp"], "adaptif"),
    "Adaptif GAF+RP": (["gaf", "rp"], "adaptif"),
}
