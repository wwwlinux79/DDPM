import torch
from torchvision import datasets, transforms


class MNISTDataset(torch.utils.data.Dataset):

    def __init__(self):
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        self.dataset = datasets.MNIST(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image


def get_dataset(name: str):

    name = name.lower()

    if name == "mnist":
        return MNISTDataset()

    raise ValueError(
        f"Unknown dataset: {name}"
    )