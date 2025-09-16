"""ignore warnings from dependencies in virtual environment"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io.image")

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import os
import argparse
from torchvision import transforms
from dataset import ShapeDetectionDataset
from model import MultiScaleDetector
from loss import DetectionLoss
from utils import generate_anchors
from dataset import collate_fn

def train_epoch(model, dataloader, criterion, optimizer, device, anchors):
    """Train for one epoch. Return average loss for the epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    # Training loop
    for images, targets in dataloader:
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # zero gradients
        optimizer.zero_grad()

        # forward
        predictions = model(images)

        # calculate loss
        loss_dict = criterion(predictions, targets, anchors)

        # back propagation
        loss = loss_dict['loss_total']
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches

def validate(model, dataloader, criterion, device, anchors):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    # Validation loop
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # forward
            predictions = model(images)

            # calculate loss
            loss_dict = criterion(predictions, targets, anchors)

            total_loss += loss_dict['loss_total'].item()
            num_batches += 1

    return total_loss / num_batches

def main():
    # Configuration
    batch_size = 16
    learning_rate = 0.001
    momentum = 0.9
    num_epochs = 50
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    # for mac user with apple silicon chips, use mps
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
        
    # Initialize dataset, model, loss, optimizer
    train_img_dir = '../datasets/detection/train'
    train_annotation_file = '../datasets/detection/train_annotations.json'
    val_img_dir = '../datasets/detection/val'
    val_annotation_file = '../datasets/detection/val_annotations.json'
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    train_dataset = ShapeDetectionDataset(train_img_dir, train_annotation_file, transform)
    val_dataset = ShapeDetectionDataset(val_img_dir, val_annotation_file, transform)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    # Generate anchors once
    feature_map_sizes = [(56, 56), (28, 28), (14, 14)]
    anchor_scales = [(16, 24, 32), (48, 64, 96), (96, 128, 192)]
    # anchor_scales = [(8, 16, 24), (32, 48, 64), (80, 112, 144)]

    anchors = generate_anchors(feature_map_sizes, anchor_scales)
    anchors = [anchor.to(device) for anchor in anchors]

    # model
    model = MultiScaleDetector().to(device)

    # initialize loss and optimizer
    criterion = DetectionLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    # Optional: Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # create directory
    os.makedirs('results', exist_ok=True)

    # Training loop with logging
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    print("=" * 100)
    print("Start Training...")
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")

        # train
        train_loss = train_epoch(model, train_dataloader, criterion, optimizer, device, anchors)
        train_losses.append(train_loss)

        # validate
        val_loss = validate(model, val_dataloader, criterion, device, anchors)
        val_losses.append(val_loss)
            
        # save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'results/best_model.pth')

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # update learning rate
        scheduler.step()
        
    # training log
    training_log = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'num_epochs': num_epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'optimizer': 'SGD',
        'momentum': momentum,
    }
    with open('results/training_log.json', 'w') as f:
        json.dump(training_log, f, indent=2)

    print("Training Completed!")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Best Model Saved at path: 'results/' directory ")
    print("=" * 100)

if __name__ == '__main__':
    main()