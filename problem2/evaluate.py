import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader
from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet

def extract_keypoints_from_heatmaps(heatmaps):
    """
    Extract (x, y) coordinates from heatmaps.
    
    Args:
        heatmaps: Tensor of shape [batch, num_keypoints, H, W]
        
    Returns:
        coords: Tensor of shape [batch, num_keypoints, 2]
    """
    # Find argmax location in each heatmap
    # Convert to (x, y) coordinates
    batch_size, num_keypoints, height, width = heatmaps.shape
    
    # Flatten heatmaps to find argmax
    heatmaps_flat = heatmaps.view(batch_size, num_keypoints, -1)
    max_indices = torch.argmax(heatmaps_flat, dim=2)  # [batch, num_keypoints]
    
    # Convert flat indices to (x, y) coordinates
    coords = torch.zeros(batch_size, num_keypoints, 2)
    coords[:, :, 0] = max_indices % width  # x coordinates
    coords[:, :, 1] = max_indices // width  # y coordinates
    
    # Scale from heatmap coordinates (64x64) to image coordinates (128x128)
    coords = coords * 2.0  # 64 -> 128
    
    return coords

def compute_pck(predictions, ground_truths, thresholds, normalize_by='bbox'):
    """
    Compute PCK at various thresholds.
    
    Args:
        predictions: Tensor of shape [N, num_keypoints, 2]
        ground_truths: Tensor of shape [N, num_keypoints, 2]
        thresholds: List of threshold values (as fraction of normalization)
        normalize_by: 'bbox' for bounding box diagonal, 'torso' for torso length
        
    Returns:
        pck_values: Dict mapping threshold to accuracy
    """
    # For each threshold:
    # Count keypoints within threshold distance of ground truth
    N, num_keypoints, _ = predictions.shape
    pck_values = {}
    
    for threshold in thresholds:
        correct_count = 0
        total_count = 0
        
        for i in range(N):
            pred = predictions[i]  # [num_keypoints, 2]
            gt = ground_truths[i]  # [num_keypoints, 2]
            
            # Compute normalization factor
            if normalize_by == 'bbox':
                # Use bounding box diagonal
                min_coords = torch.min(gt, dim=0)[0]
                max_coords = torch.max(gt, dim=0)[0]
                normalize_factor = torch.norm(max_coords - min_coords)
            elif normalize_by == 'torso':
                # Use torso length (distance between head and average of feet)
                head = gt[0]  # head is first keypoint
                left_foot = gt[3]  # left foot is 4th keypoint
                right_foot = gt[4]  # right foot is 5th keypoint
                avg_foot = (left_foot + right_foot) / 2
                normalize_factor = torch.norm(head - avg_foot)
            else:
                normalize_factor = 1.0
            
            # Compute distances for each keypoint
            distances = torch.norm(pred - gt, dim=1)  # [num_keypoints]
            threshold_distance = threshold * normalize_factor
            
            # Count correct keypoints
            correct = (distances <= threshold_distance).sum().item()
            correct_count += correct
            total_count += num_keypoints
        
        pck_values[threshold] = correct_count / total_count
    
    return pck_values

def plot_pck_curves(pck_heatmap, pck_regression, save_path):
    """
    Plot PCK curves comparing both methods.
    """
    thresholds = list(pck_heatmap.keys())
    heatmap_accs = list(pck_heatmap.values())
    regression_accs = list(pck_regression.values())
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, heatmap_accs, 'b-o', label='Heatmap Regression', linewidth=2, markersize=6)
    plt.plot(thresholds, regression_accs, 'r-s', label='Direct Regression', linewidth=2, markersize=6)
    
    plt.xlabel('PCK Threshold (fraction of normalization factor)')
    plt.ylabel('PCK Accuracy')
    plt.title('PCK Comparison: Heatmap vs Direct Regression')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, max(thresholds))
    plt.ylim(0, 1)
    
    # Add some key threshold markers
    for threshold in [0.1, 0.2, 0.3, 0.4, 0.5]:
        if threshold in thresholds:
            plt.axvline(x=threshold, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def visualize_predictions(image, pred_keypoints, gt_keypoints, save_path):
    """
    Visualize predicted and ground truth keypoints on image.
    """
    # Convert image tensor to numpy
    if isinstance(image, torch.Tensor):
        image = image.squeeze().cpu().numpy()
    
    # Convert keypoints to numpy
    if isinstance(pred_keypoints, torch.Tensor):
        pred_keypoints = pred_keypoints.cpu().numpy()
    if isinstance(gt_keypoints, torch.Tensor):
        gt_keypoints = gt_keypoints.cpu().numpy()
    
    plt.figure(figsize=(8, 8))
    plt.imshow(image, cmap='gray')
    
    # Keypoint names and colors
    keypoint_names = ['Head', 'Left Hand', 'Right Hand', 'Left Foot', 'Right Foot']
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    
    # Plot ground truth keypoints
    for i, (name, color) in enumerate(zip(keypoint_names, colors)):
        gt_x, gt_y = gt_keypoints[i]
        plt.scatter(gt_x, gt_y, c=color, s=100, marker='o', 
                   label=f'GT {name}', edgecolors='white', linewidth=2)
    
    # Plot predicted keypoints
    for i, (name, color) in enumerate(zip(keypoint_names, colors)):
        pred_x, pred_y = pred_keypoints[i]
        plt.scatter(pred_x, pred_y, c=color, s=100, marker='x', 
                   label=f'Pred {name}', linewidth=3)
    
    plt.title('Keypoint Predictions vs Ground Truth')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def evaluate_models():
    """
    Main evaluation function to compare both models.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')

    
    # Load models
    heatmap_model = HeatmapNet(num_keypoints=5)
    regression_model = RegressionNet(num_keypoints=5)
    
    heatmap_model.load_state_dict(torch.load('./results/heatmap_model.pth', map_location=device))
    regression_model.load_state_dict(torch.load('./results/regression_model.pth', map_location=device))
    
    heatmap_model.to(device)
    regression_model.to(device)
    heatmap_model.eval()
    regression_model.eval()
    
    # Load validation dataset
    val_dataset_heatmap = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    
    val_dataset_regression = KeypointDataset(
        image_dir='../datasets/keypoints/val',
        annotation_file='../datasets/keypoints/val_annotations.json',
        output_type='regression'
    )
    
    val_loader_heatmap = DataLoader(val_dataset_heatmap, batch_size=32, shuffle=False)
    val_loader_regression = DataLoader(val_dataset_regression, batch_size=32, shuffle=False)
    
    # Collect predictions and ground truths
    all_heatmap_preds = []
    all_regression_preds = []
    all_gt_coords = []
    all_images = []
    
    print("Evaluating heatmap model...")
    with torch.no_grad():
        for images, targets in val_loader_heatmap:
            images = images.to(device)
            heatmap_preds = heatmap_model(images)
            
            # Extract keypoints from heatmaps
            pred_coords = extract_keypoints_from_heatmaps(heatmap_preds)
            all_heatmap_preds.append(pred_coords.cpu())
            all_images.append(images.cpu())
    
    print("Evaluating regression model...")
    with torch.no_grad():
        for images, targets in val_loader_regression:
            images = images.to(device)
            regression_preds = regression_model(images)
            
            # Reshape predictions to [batch, num_keypoints, 2]
            # Regression model outputs [0,1] range, scale to [0,128] image coordinates
            pred_coords = regression_preds.view(-1, 5, 2) * 128.0  # Scale to image coordinates
            all_regression_preds.append(pred_coords.cpu())
            
            # Store ground truth coordinates
            # Ground truth is already in [0,128] range from dataset
            gt_coords = targets.view(-1, 5, 2) * 128.0  # Scale from [0,1] to [0,128]
            all_gt_coords.append(gt_coords)
    
    # Concatenate all predictions
    all_heatmap_preds = torch.cat(all_heatmap_preds, dim=0)
    all_regression_preds = torch.cat(all_regression_preds, dim=0)
    all_gt_coords = torch.cat(all_gt_coords, dim=0)
    all_images = torch.cat(all_images, dim=0)
    
    # Compute PCK at various thresholds
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    
    print("Computing PCK for heatmap model...")
    pck_heatmap = compute_pck(all_heatmap_preds, all_gt_coords, thresholds, normalize_by='bbox')
    
    print("Computing PCK for regression model...")
    pck_regression = compute_pck(all_regression_preds, all_gt_coords, thresholds, normalize_by='bbox')
    
    # Print results
    print("\nPCK Results:")
    print("Threshold\tHeatmap\tRegression")
    for threshold in thresholds:
        print(f"{threshold:.2f}\t\t{pck_heatmap[threshold]:.4f}\t{pck_regression[threshold]:.4f}")
    
    # Plot PCK curves
    plot_pck_curves(pck_heatmap, pck_regression, 'results/visualizations/pck_comparison.png')
    print("PCK curves saved as 'results/visualizations/pck_comparison.png'")
    
    # Visualize some sample predictions
    os.makedirs('results/visualizations', exist_ok=True)
    for i in range(min(10, len(all_images))):
        visualize_predictions(
            all_images[i], 
            all_heatmap_preds[i], 
            all_gt_coords[i], 
            f'results/visualizations/heatmap_sample_{i}.png'
        )
        visualize_predictions(
            all_images[i], 
            all_regression_preds[i], 
            all_gt_coords[i], 
            f'results/visualizations/regression_sample_{i}.png'
        )
    
    print("Sample visualizations saved in 'results/visualizations' directory")
    
    return pck_heatmap, pck_regression

if __name__ == '__main__':
    evaluate_models()