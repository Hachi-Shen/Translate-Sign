from typing import Dict, Any

import torch
from torch.utils.data import DataLoader

from data.dataset import ImageFolderDataset
from models.model import SimpleCNN
from utils.device import get_device


def evaluate(config: Dict[str, Any], checkpoint_path: str) -> None:
    device = get_device(config["training"]["device"])
    dataset = ImageFolderDataset(
        config["paths"]["data_dir"], image_size=config["model"]["input_size"]
    )
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False)

    model = SimpleCNN(num_classes=config["model"]["num_classes"]).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / max(total, 1)
    print(f"Accuracy: {accuracy:.4f}")
