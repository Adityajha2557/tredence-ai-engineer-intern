import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 20
LAMBDAS = [1e-4, 1e-3, 5e-3]
SPARSITY_THRESHOLD = 1e-2


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.zeros_(self.gate_scores)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self):
        return torch.sigmoid(self.gate_scores).sum()


class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.prunable_layers = nn.ModuleList([
            PrunableLinear(3072, 512),
            PrunableLinear(512, 256),
            PrunableLinear(256, 128),
            PrunableLinear(128, 10),
        ])
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn1(self.prunable_layers[0](x)))
        x = F.relu(self.bn2(self.prunable_layers[1](x)))
        x = F.relu(self.bn3(self.prunable_layers[2](x)))
        return self.prunable_layers[3](x)

    def total_sparsity_loss(self):
        return sum(layer.sparsity_loss() for layer in self.prunable_layers)

    def compute_sparsity_level(self):
        all_gates = torch.cat([layer.get_gates().flatten() for layer in self.prunable_layers])
        return (all_gates < SPARSITY_THRESHOLD).float().mean().item() * 100

    def get_all_gates(self):
        return torch.cat([layer.get_gates().flatten() for layer in self.prunable_layers]).cpu().numpy()


def get_dataloaders():
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train_ds = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test_ds = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True),
    )


def train(lam, train_loader, test_loader):
    model = SelfPruningNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            cls_loss = F.cross_entropy(logits, labels)
            sparse_loss = model.total_sparsity_loss()
            loss = cls_loss + lam * sparse_loss
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total * 100
    sparsity = model.compute_sparsity_level()
    gates = model.get_all_gates()
    return acc, sparsity, gates


def plot_gate_distribution(gates, lam, best=False):
    plt.figure(figsize=(8, 4))
    plt.hist(gates, bins=100, color="#2563eb" if not best else "#16a34a", edgecolor="none", alpha=0.85)
    plt.xlabel("Gate Value")
    plt.ylabel("Count")
    plt.title(f"Gate Distribution (λ={lam})" + (" [Best Model]" if best else ""))
    plt.tight_layout()
    filename = f"gate_dist_lambda_{str(lam).replace('.', '_')}.png"
    plt.savefig(filename, dpi=150)
    plt.close()
    return filename


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()

    results = []
    all_gates = {}
    print(f"\n{'Lambda':<12} {'Test Acc (%)':<16} {'Sparsity (%)':<14}")
    print("-" * 42)
    for lam in LAMBDAS:
        acc, sparsity, gates = train(lam, train_loader, test_loader)
        results.append((lam, acc, sparsity))
        all_gates[lam] = gates
        print(f"{lam:<12} {acc:<16.2f} {sparsity:<14.2f}")

    best_lam = max(results, key=lambda r: r[1] - 0.5 * r[2])[0]
    for lam, acc, sparsity in results:
        plot_gate_distribution(all_gates[lam], lam, best=(lam == best_lam))

    print(f"\nBest λ (accuracy-sparsity balance): {best_lam}")
    print("Gate distribution plots saved.")
