import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet
from evaluate import extract_keypoints_from_heatmaps, compute_pck, visualize_predictions

def ablation_study(dataset, model_class):
    """
    Conduct ablation studies on key hyperparameters.
    
    Experiments to run:
    1. Effect of heatmap resolution (32x32 vs 64x64 vs 128x128)
    2. Effect of Gaussian sigma (1.0, 2.0, 3.0, 4.0)
    3. Effect of skip connections (with vs without)
    """
    # Run experiments and save results
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    
    results = {}
    
    # Experiment 1: Effect of heatmap resolution
    print("Running ablation study: Heatmap resolution...")
    heatmap_sizes = [32, 64, 128]
    resolution_results = {}
    
    for heatmap_size in heatmap_sizes:
        print(f"Testing heatmap size: {heatmap_size}x{heatmap_size}")
        
        # Create dataset with different heatmap size
        train_dataset = KeypointDataset(
            image_dir='../datasets/keypoints/train',
            annotation_file='../datasets/keypoints/train_annotations.json',
            output_type='heatmap',
            heatmap_size=heatmap_size,
            sigma=2.0
        )
        
        val_dataset = KeypointDataset(
            image_dir='../datasets/keypoints/val',
            annotation_file='../datasets/keypoints/val_annotations.json',
            output_type='heatmap',
            heatmap_size=heatmap_size,
            sigma=2.0
        )
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Train model with correct output size
        model = HeatmapNet(num_keypoints=5, output_size=heatmap_size, use_skip_connections=True)
        model.to(device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        best_val_loss = float('inf')
        for epoch in range(20):  # Shorter training for ablation
            # Training
            model.train()
            train_loss = 0.0
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, targets in val_loader:
                    images, targets = images.to(device), targets.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        resolution_results[f'{heatmap_size}x{heatmap_size}'] = best_val_loss
    
    results['heatmap_resolution'] = resolution_results
    
    # Experiment 2: Effect of Gaussian sigma
    print("Running ablation study: Gaussian sigma...")
    sigma_values = [1.0, 2.0, 3.0, 4.0]
    sigma_results = {}
    
    for sigma in sigma_values:
        print(f"Testing sigma: {sigma}")
        
        # Create dataset with different sigma
        train_dataset = KeypointDataset(
            image_dir='../datasets/keypoints/train',
            annotation_file='../datasets/keypoints/train_annotations.json',
            output_type='heatmap',
            heatmap_size=64,
            sigma=sigma
        )
        
        val_dataset = KeypointDataset(
            image_dir='../datasets/keypoints/val',
            annotation_file='../datasets/keypoints/val_annotations.json',
            output_type='heatmap',
            heatmap_size=64,
            sigma=sigma
        )
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Train model (use original HeatmapNet for 64x64)
        model = HeatmapNet(num_keypoints=5, output_size=64, use_skip_connections=True)
        model.to(device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        best_val_loss = float('inf')
        for epoch in range(20):
            # Training
            model.train()
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            
            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, targets in val_loader:
                    images, targets = images.to(device), targets.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        sigma_results[f'sigma_{sigma}'] = best_val_loss
    
    results['gaussian_sigma'] = sigma_results
    
    # Experiment 3: Effect of skip connections
    print("Running ablation study: Skip connections...")
    
    # Train model with skip connections (original)
    train_dataset = KeypointDataset(
        image_dir='../datasets/keypoints/train',
        annotation_file='../datasets/keypoints/train_annotations.json',
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    
    val_dataset = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Train original model with skip connections
    model_with_skip = HeatmapNet(num_keypoints=5, output_size=64, use_skip_connections=True)
    model_with_skip.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model_with_skip.parameters(), lr=0.001)
    
    best_val_loss_with_skip = float('inf')
    for epoch in range(20):
        model_with_skip.train()
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model_with_skip(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        
        model_with_skip.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model_with_skip(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        if val_loss < best_val_loss_with_skip:
            best_val_loss_with_skip = val_loss
    
    # Train model without skip connections
    model_without_skip = HeatmapNet(num_keypoints=5, output_size=64, use_skip_connections=False)
    model_without_skip.to(device)
    
    optimizer = optim.Adam(model_without_skip.parameters(), lr=0.001)
    
    best_val_loss_without_skip = float('inf')
    for epoch in range(20):
        model_without_skip.train()
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model_without_skip(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        
        model_without_skip.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model_without_skip(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        if val_loss < best_val_loss_without_skip:
            best_val_loss_without_skip = val_loss
    
    results['skip_connections'] = {
        'with_skip': best_val_loss_with_skip,
        'without_skip': best_val_loss_without_skip
    }
    
    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/ablation_study.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Ablation study completed. Results saved to results/ablation_study.json")
    return results

def analyze_failure_cases(model, test_loader):
    """
    Identify and visualize failure cases.
    
    Find examples where:
    1. Heatmap succeeds but regression fails
    2. Regression succeeds but heatmap fails
    3. Both methods fail
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    
    # Load both models
    heatmap_model = HeatmapNet(num_keypoints=5, output_size=64, use_skip_connections=True)
    regression_model = RegressionNet(num_keypoints=5)
    
    heatmap_model.load_state_dict(torch.load('./results/heatmap_model.pth', map_location=device, weights_only=True))
    regression_model.load_state_dict(torch.load('./results/regression_model.pth', map_location=device, weights_only=True))
    
    heatmap_model.to(device)
    regression_model.to(device)
    heatmap_model.eval()
    regression_model.eval()
    
    # Load test datasets
    test_dataset_heatmap = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    
    test_dataset_regression = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='regression'
    )
    
    test_loader_heatmap = DataLoader(test_dataset_heatmap, batch_size=1, shuffle=False)
    test_loader_regression = DataLoader(test_dataset_regression, batch_size=1, shuffle=False)
    
    failure_cases = {
        'heatmap_success_regression_fail': [],
        'regression_success_heatmap_fail': [],
        'both_fail': []
    }
    
    # Define success threshold (PCK at 0.2 threshold)
    success_threshold = 0.2
    
    print("Analyzing failure cases...")
    
    with torch.no_grad():
        for i, ((images_hm, targets_hm), (images_reg, targets_reg)) in enumerate(zip(test_loader_heatmap, test_loader_regression)):
            if i >= 200:  # Limit analysis to first 200 samples
                break
            
            images_hm = images_hm.to(device)
            images_reg = images_reg.to(device)
            
            # Get predictions
            heatmap_preds = heatmap_model(images_hm)
            regression_preds = regression_model(images_reg)
            
            # Extract keypoints
            heatmap_coords = extract_keypoints_from_heatmaps(heatmap_preds)
            regression_coords = regression_preds.view(-1, 5, 2) * 128.0
            
            # Ground truth coordinates
            gt_coords = targets_reg.view(-1, 5, 2) * 128.0
            
            # Compute PCK for both methods
            heatmap_pck = compute_pck(heatmap_coords.cpu(), gt_coords.cpu(), [success_threshold], normalize_by='bbox')
            regression_pck = compute_pck(regression_coords.cpu(), gt_coords.cpu(), [success_threshold], normalize_by='bbox')
            
            heatmap_accuracy = heatmap_pck[success_threshold]
            regression_accuracy = regression_pck[success_threshold]
            
            # Categorize failure cases
            if heatmap_accuracy > 0.8 and regression_accuracy < 0.5:
                failure_cases['heatmap_success_regression_fail'].append({
                    'index': i,
                    'heatmap_accuracy': heatmap_accuracy,
                    'regression_accuracy': regression_accuracy,
                    'image': images_hm.cpu(),
                    'heatmap_pred': heatmap_coords.cpu(),
                    'regression_pred': regression_coords.cpu(),
                    'ground_truth': gt_coords.cpu()
                })
            elif regression_accuracy > 0.8 and heatmap_accuracy < 0.5:
                failure_cases['regression_success_heatmap_fail'].append({
                    'index': i,
                    'heatmap_accuracy': heatmap_accuracy,
                    'regression_accuracy': regression_accuracy,
                    'image': images_hm.cpu(),
                    'heatmap_pred': heatmap_coords.cpu(),
                    'regression_pred': regression_coords.cpu(),
                    'ground_truth': gt_coords.cpu()
                })
            elif heatmap_accuracy < 0.3 and regression_accuracy < 0.3:
                failure_cases['both_fail'].append({
                    'index': i,
                    'heatmap_accuracy': heatmap_accuracy,
                    'regression_accuracy': regression_accuracy,
                    'image': images_hm.cpu(),
                    'heatmap_pred': heatmap_coords.cpu(),
                    'regression_pred': regression_coords.cpu(),
                    'ground_truth': gt_coords.cpu()
                })
    
    # Visualize failure cases
    os.makedirs('results/failure_cases', exist_ok=True)
    
    for case_type, cases in failure_cases.items():
        print(f"Found {len(cases)} cases for {case_type}")
        
        # Visualize first 5 cases of each type
        for j, case in enumerate(cases[:5]):
            # Visualize heatmap prediction
            visualize_predictions(
                case['image'][0],
                case['heatmap_pred'][0],
                case['ground_truth'][0],
                f'results/failure_cases/{case_type}_heatmap_{j}.png'
            )
            
            # Visualize regression prediction
            visualize_predictions(
                case['image'][0],
                case['regression_pred'][0],
                case['ground_truth'][0],
                f'results/failure_cases/{case_type}_regression_{j}.png'
            )
    
    # Save failure case analysis
    failure_summary = {
        'heatmap_success_regression_fail': len(failure_cases['heatmap_success_regression_fail']),
        'regression_success_heatmap_fail': len(failure_cases['regression_success_heatmap_fail']),
        'both_fail': len(failure_cases['both_fail'])
    }
    
    with open('results/failure_analysis.json', 'w') as f:
        json.dump(failure_summary, f, indent=2)
    
    print("Failure case analysis completed.")
    print(f"Results: {failure_summary}")
    print("Visualizations saved in results/failure_cases/")
    
    return failure_cases

def main():
    """
    Run all baseline experiments.
    """
    print("Starting baseline experiments...")
    
    # Run ablation study
    ablation_results = ablation_study(None, None)
    
    # Run failure case analysis
    failure_results = analyze_failure_cases(None, None)
    
    print("All baseline experiments completed!")

if __name__ == '__main__':
    main()