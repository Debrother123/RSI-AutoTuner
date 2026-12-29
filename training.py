"""Fashion-MNIST 的分层划分与 CPU 训练。每次 fit 都从头训练一个模型。"""

import torch
from torch import nn


BATCH_SIZE = 64


def split_indices(labels, seed, n_train, n_val, n_holdout):
    """按类打乱官方训练集，依次分配开发集和可选的本地留出集。"""
    sizes = {"mlp_train": n_train, "mlp_val": n_val, "cnn_train": n_train,
             "cnn_val": n_val, "holdout": n_holdout}
    if labels.ndim != 1 or ((labels < 0) | (labels > 9)).any():
        raise ValueError("需要一维的 Fashion-MNIST 类别标签")
    if n_train <= 0 or n_val <= 0 or n_holdout < 0 or any(n % 10 for n in sizes.values()):
        raise ValueError("训练和验证样本数须为 10 的正整数倍，留出集还允许为 0")

    rng = torch.Generator().manual_seed(seed)
    parts = {name: [] for name in sizes}
    for label in range(10):
        indices = torch.where(labels == label)[0]
        if len(indices) < sum(sizes.values()) // 10:
            raise ValueError(f"类别 {label} 样本不足，无法互斥划分")
        shuffled = indices[torch.randperm(len(indices), generator=rng)]
        start = 0
        for name, size in sizes.items():
            end = start + size // 10
            parts[name].extend(shuffled[start:end].tolist())
            start = end
    return parts


def _network(model, dropout):
    if model == "mlp":
        layers = [
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        ]
    elif model == "cnn":
        layers = [
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
        ]
    else:
        raise ValueError(f"未知模型 {model!r}")
    return nn.Sequential(*layers, nn.Dropout(dropout), nn.Linear(64, 10))


def _epoch(network, data, optimizer=None, rng=None):
    images, labels = data
    count = len(labels)
    if not count or images.shape != (count, 28, 28) or labels.ndim != 1:
        raise ValueError("需要非空的 [N, 28, 28] 图像与对应的 [N] 标签")
    training = optimizer is not None
    network.train(training)
    order = torch.randperm(count, generator=rng) if training else torch.arange(count)
    loss_sum, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for indices in order.split(BATCH_SIZE):
            x = images[indices].unsqueeze(1).float() / 255
            y = labels[indices]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = network(x)
            loss = nn.functional.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
    return {"loss": loss_sum / count, "acc": correct / count}


def evaluate(network, data):
    """关闭 Dropout 和梯度，按样本平均交叉熵与准确率。"""
    return _epoch(network, data)


def fit(model, config, seed, train, val, epochs):
    """返回逐轮训练、验证曲线及最后一轮权重，不挑选中途检查点。"""
    if epochs <= 0:
        raise ValueError("epochs 必须为正整数")
    # 隔离模型初始化与 Dropout 的随机状态，批次顺序另用独立生成器。
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        order_rng = torch.Generator().manual_seed(seed)
        network = _network(model, config["dropout"])
        optimizer = torch.optim.AdamW(network.parameters(), lr=config["lr"],
                                      weight_decay=config["weight_decay"])
        curve = []
        for epoch in range(1, epochs + 1):
            train_stats = _epoch(network, train, optimizer, order_rng)
            val_stats = evaluate(network, val)
            curve.append({
                "epoch": epoch,
                "train_loss": train_stats["loss"], "train_acc": train_stats["acc"],
                "val_loss": val_stats["loss"], "val_acc": val_stats["acc"],
            })
    return curve, network
