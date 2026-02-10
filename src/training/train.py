from typing import Dict, Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import ImageFolderDataset
from models.model import SimpleCNN
from utils.device import get_device


def train(config: Dict[str, Any]) -> None:
    device = get_device(config["training"]["device"])
    dataset = ImageFolderDataset(
        config["paths"]["data_dir"], image_size=config["model"]["input_size"]
    )
    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
    )

    model = SimpleCNN(num_classes=config["model"]["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    model.train()
    for epoch in range(config["training"]["epochs"]):
        epoch_loss = 0.0
        for images, labels in tqdm(loader, desc=f"Epoch {epoch + 1}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(len(loader), 1)
        print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}")

    checkpoint_path = f"{config['paths']['checkpoint_dir']}/model.pt"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")
