import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import os
from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet

def train_heatmap_model(model, train_loader, val_loader, num_epochs=30):
    """
    Train the heatmap-based model.
    
    Uses MSE loss between predicted and target heatmaps.
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # Training loop
    # Log losses and save best model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    model.to(device)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for batch_idx, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), './results/heatmap_model.pth')
    
    return train_losses, val_losses

def train_regression_model(model, train_loader, val_loader, num_epochs=30):
    """
    Train the direct regression model.
    
    Uses MSE loss between predicted and target coordinates.
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # Training loop
    # Log losses and save best model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for batch_idx, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), './results/regression_model.pth')
    
    return train_losses, val_losses

def main():
    # training parameters
    num_epochs = 30
    batch_size = 32
    num_keypoints = 5

    # create directory for results
    os.makedirs('results', exist_ok=True)
    

    # Train both models with same data
    # Save training logs for comparison
    print("Loading datasets...")
    
    # Create datasets
    train_dataset_heatmap = KeypointDataset(
        image_dir='../datasets/keypoints/train',
        annotation_file='../datasets/keypoints/train_annotations.json',
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    
    val_dataset_heatmap = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    
    train_dataset_regression = KeypointDataset(
        image_dir='../datasets/keypoints/train',
        annotation_file='../datasets/keypoints/train_annotations.json',
        output_type='regression'
    )
    
    val_dataset_regression = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='regression'
    )
    
    # Create data loaders
    train_loader_heatmap = DataLoader(train_dataset_heatmap, batch_size=batch_size, shuffle=True)
    val_loader_heatmap = DataLoader(val_dataset_heatmap, batch_size=batch_size, shuffle=False)
    
    train_loader_regression = DataLoader(train_dataset_regression, batch_size=batch_size, shuffle=True)
    val_loader_regression = DataLoader(val_dataset_regression, batch_size=batch_size, shuffle=False)
    
    # Initialize models
    heatmap_model = HeatmapNet(num_keypoints=num_keypoints)
    regression_model = RegressionNet(num_keypoints=num_keypoints)
    
    print("Training heatmap model...")
    heatmap_train_losses, heatmap_val_losses = train_heatmap_model(
        heatmap_model, train_loader_heatmap, val_loader_heatmap, num_epochs=num_epochs
    )
    
    print("Training regression model...")
    regression_train_losses, regression_val_losses = train_regression_model(
        regression_model, train_loader_regression, val_loader_regression, num_epochs=num_epochs
    )
    
    # Save training logs
    training_log = {
        'heatmap': {
            'train_losses': heatmap_train_losses,
            'val_losses': heatmap_val_losses
        },
        'regression': {
            'train_losses': regression_train_losses,
            'val_losses': regression_val_losses
        }
    }
    
    with open('./results/training_log.json', 'w') as f:
        json.dump(training_log, f, indent=2)
    
    print("Training completed!")
    print("Models saved as: ./results/heatmap_model.pth, ./results/regression_model.pth")
    print("Training logs saved as: ./results/training_log.json")

if __name__ == '__main__':
    main()