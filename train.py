import argparse
import random

import numpy as np
import yaml
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import os

from model import SimpleNet

# Load config (YAML for easy editing)
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Training transform: augment with random crop + flip, then the same normalization as eval.
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4), # pad to 40x40 then crop back to 32x32 -> translation invariance, same tensor shape
    transforms.RandomHorizontalFlip(), # mirrors are valid CIFAR-10 samples; upside-down would not be (see notes/understanding.md)
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Eval transform: no augmentation, so val/test measure the model on the real, fixed images.
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def set_seed(seed: int) -> None:
    """Seed every RNG that affects this run's outcome (weight init, train/val split, batch order)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the default CUDA generator


def get_loaders(seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test dataloaders. `seed` fixes the train/val split and the train shuffle order."""
    # Ensure train and test data directories exist
    os.makedirs(config['paths']['train_dir'], exist_ok=True)
    os.makedirs(config['paths']['test_dir'], exist_ok=True)

    # Two views of the same train=True data: augmented (for the train split)
    # and clean (for the val split). Splitting both with the same seed gives
    # identical index membership either way, so val never sees augmentation.
    dataset_train_full = datasets.CIFAR10(
        root=config['paths']['train_dir'],
        train=True,
        download=True,
        transform=train_transform
    )
    dataset_val_full = datasets.CIFAR10(
        root=config['paths']['train_dir'],
        train=True,
        download=True,
        transform=eval_transform
    )
    dataset_test = datasets.CIFAR10(
        root=config['paths']['test_dir'],
        train=False,
        download=True,
        transform=eval_transform
    )

    # Split train into train/val (e.g., 90% train, 10% val)
    val_split = config['hyperparameters'].get('val_split', 0.1)
    n_total = len(dataset_train_full)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    dataset_train, _ = random_split(
        dataset_train_full,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed)
    )
    _, dataset_val = random_split(
        dataset_val_full,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed)
    )

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=config['hyperparameters']['batch_size'],
        shuffle=True,
        num_workers=config['hyperparameters']['num_workers'],
        generator=torch.Generator().manual_seed(seed)
    )
    dataloader_val = DataLoader(
        dataset_val,
        batch_size=config['hyperparameters']['batch_size'],
        shuffle=False,
        num_workers=config['hyperparameters']['num_workers']
    )
    dataloader_test = DataLoader(
        dataset_test,
        batch_size=config['hyperparameters']['batch_size'],
        shuffle=False,
        num_workers=config['hyperparameters']['num_workers']
    )
    return dataloader_train, dataloader_val, dataloader_test


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def train(model, dataloader_train, dataloader_val, criterion, optimizer, scheduler, device):
    epochs = config['hyperparameters']['epochs']
    for epoch in range(epochs):
        model.train()  # re-enter train mode each epoch -- evaluate() leaves the model in eval mode after validation, and BatchNorm needs live batch stats while training
        running_loss = 0.0
        with tqdm(
            dataloader_train,
            desc=f"Epoch {epoch+1}/{epochs}",
            leave=True,
            unit="batch"
        ) as progress_bar:
            for i, (inputs, labels) in enumerate(progress_bar):
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                avg_loss = running_loss / (i + 1)
                progress_bar.set_postfix({'loss': avg_loss})
        avg_train_loss = running_loss / len(dataloader_train)
        val_loss, val_acc = evaluate(model, dataloader_val, criterion, device)
        print(f"Epoch {epoch+1} finished. Train loss: {avg_train_loss:.3f} | Val loss: {val_loss:.3f} | Val acc: {val_acc:.2f}% | LR: {scheduler.get_last_lr()[0]:.5f}")
        scheduler.step()  # decay LR once per epoch, after the epoch's optimizer.step() calls
    print('Finished Training')


# Function to test the neural network and print accuracy
def test(model, dataloader_test, device):
    model.eval()  # Set the model to evaluation mode
    correct = 0  # Count of correct predictions
    total = 0  # Total number of samples
    with torch.no_grad():  # No need to compute gradients during testing (save memory)
        for images, labels in dataloader_test:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)  # Get model predictions
            _, predicted = torch.max(outputs, 1)  # Get predicted class
            total += labels.size(0)  # Update total count
            correct += (predicted == labels).sum().item()  # Update correct count
    # Print accuracy as a percentage
    print(f'Accuracy of the network on the 10000 test images: {100 * correct / total:.2f} %')


def main():
    parser = argparse.ArgumentParser(description='Train SimpleNet on CIFAR-10.')
    parser.add_argument(
        '--seed', type=int, default=0,
        help='Seed for weight init, train/val split, and batch order (run 0/1/2 for the 3-seed ablation protocol).'
    )
    args = parser.parse_args()
    set_seed(args.seed)

    # Select device: use GPU if available, otherwise use CPU
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Get data loaders for training and testing
    dataloader_train, dataloader_val, dataloader_test = get_loaders(args.seed)

    # Create the neural network and move it to the selected device
    model = SimpleNet().to(device)

    # Define the loss function (cross-entropy for classification)
    criterion = nn.CrossEntropyLoss(label_smoothing=config['hyperparameters']['label_smoothing'])

    # Define the optimizer (SGD with learning rate, momentum, and weight decay from config)
    optimizer = optim.SGD(
        model.parameters(),
        lr=config['hyperparameters']['lr'],
        momentum=config['hyperparameters']['momentum'],
        weight_decay=config['hyperparameters']['weight_decay']
    )

    # Cosine decay from lr down to ~0 over the full run -- pairs with the epochs bump above,
    # since every prior run's loss was still dropping at epoch 10 under a flat LR
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['hyperparameters']['epochs'])

    train(model, dataloader_train, dataloader_val, criterion, optimizer, scheduler, device)
    test_loss, test_acc = evaluate(model, dataloader_test, criterion, device)
    print(f'Test loss: {test_loss:.3f} | Test acc: {test_acc:.2f}%')

    # Save the trained model's parameters to a file
    os.makedirs(os.path.dirname(config['paths']['model_path']), exist_ok=True)  # Create weights dir if missing
    torch.save(model.state_dict(), config['paths']['model_path']) # Save the model's parameters to a pth file
    print(f"Model saved to {config['paths']['model_path']}")

if __name__ == '__main__':
    main()
