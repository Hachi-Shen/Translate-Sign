from pathlib import Path
# Import typing helper for the return type annotation.
from typing import Tuple

# Import PyTorch for tensors used in typing and runtime.
import torch
# Import Dataset base class for building a custom dataset.
from torch.utils.data import Dataset
# Import torchvision transforms for preprocessing images.
from torchvision import transforms
# Import PIL to load image files.
from PIL import Image


# Define a dataset that reads images from a folder structure.
class ImageFolderDataset(Dataset):
    # Initialize the dataset with a root folder and target image size.
    def __init__(self, root: str, image_size: int = 224) -> None:
        # Store the root path as a Path object for easy path operations.
        self.root = Path(root)
        # Collect all .jpg and .png files under the root directory.
        self.samples = list(self.root.rglob("*.jpg")) + list(self.root.rglob("*.png"))
        # Build a composed transform pipeline for resizing and tensor conversion.
        self.transform = transforms.Compose(
            [
                # Resize images to a fixed square size.
                transforms.Resize((image_size, image_size)),
                # Convert PIL images to PyTorch tensors.
                transforms.ToTensor(),
            ]
        )

    # Return the total number of samples in the dataset.
    def __len__(self) -> int:
        # Length is simply the number of collected image paths.
        return len(self.samples)

    # Return a single sample (image tensor and label) by index.
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        # Get the image path at the specified index.
        path = self.samples[index]
        # Infer the label from the parent folder name if it's a digit, else use 0.
        label = int(path.parent.name) if path.parent.name.isdigit() else 0
        # Load the image and ensure it is in RGB format.
        image = Image.open(path).convert("RGB")
        # Apply transforms and return the image tensor with its label.
        return self.transform(image), label
