import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import json
import argparse
from torch.utils.data import DataLoader
from torchvision import transforms
from utils import compute_iou, generate_anchors
from dataset import ShapeDetectionDataset, collate_fn
from model import MultiScaleDetector
import torch.nn.functional as F

def compute_ap(predictions, ground_truths, iou_threshold=0.5):
    """Compute Average Precision for a single class."""
    if len(predictions['boxes']) == 0:
        return 0.0
    
    # Sort predictions by confidence score
    sorted_indices = torch.argsort(predictions['scores'], descending=True)
    sorted_boxes = predictions['boxes'][sorted_indices]
    sorted_scores = predictions['scores'][sorted_indices]
    sorted_labels = predictions['labels'][sorted_indices]
    
    # Get ground truth boxes
    gt_boxes = ground_truths['boxes']
    gt_labels = ground_truths['labels']
    
    # Find matching class
    pred_class = sorted_labels[0].item() if len(sorted_labels) > 0 else 0
    gt_mask = (gt_labels == pred_class)
    gt_boxes_class = gt_boxes[gt_mask]
    
    if len(gt_boxes_class) == 0:
        return 0.0
    
    # Track matched ground truth boxes
    gt_matched = torch.zeros(len(gt_boxes_class), dtype=torch.bool)
    
    # Calculate precision and recall
    tp = torch.zeros(len(sorted_boxes))
    fp = torch.zeros(len(sorted_boxes))
    
    for i, pred_box in enumerate(sorted_boxes):
        if len(gt_boxes_class) == 0:
            fp[i] = 1
            continue
            
        # Use existing compute_iou function
        ious = compute_iou(pred_box.unsqueeze(0), gt_boxes_class)
        max_iou, max_idx = ious.max(dim=1)
        
        if max_iou >= iou_threshold and not gt_matched[max_idx]:
            tp[i] = 1
            gt_matched[max_idx] = True
        else:
            fp[i] = 1
    
    # Calculate cumulative precision and recall
    tp_cumsum = torch.cumsum(tp, dim=0)
    fp_cumsum = torch.cumsum(fp, dim=0)
    
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
    recall = tp_cumsum / len(gt_boxes_class)
    
    # Calculate AP using 11-point interpolation
    ap = 0.0
    for t in torch.arange(0, 1.1, 0.1):
        if torch.sum(recall >= t) == 0:
            p = 0
        else:
            p = torch.max(precision[recall >= t])
        ap += p / 11
    
    return ap.item()

def visualize_detections(image, predictions, ground_truth, save_path):
    """Visualize predictions and ground truth boxes."""
    print(f"\n=== Visualizing to: {save_path} ===")
    print(f"Predictions: {len(predictions.get('boxes', []))} boxes")
    print(f"Ground truth: {len(ground_truth.get('boxes', []))} boxes")
    
    # overwrite existing file
    if os.path.exists(save_path):
        os.remove(save_path)
        print(f"Removed existing file: {save_path}")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Denormalize image for visualization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(image.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(image.device)
    image = image * std + mean
    image = torch.clamp(image, 0, 1)
    
    # Convert to numpy and display
    image_np = image.permute(1, 2, 0).cpu().numpy()
    ax.imshow(image_np)
    
    # Define colors for different classes
    class_colors = {
        0: '#FF0000',  # red - Circle
        1: '#0000FF',  # blue - Square  
        2: '#FF8000'   # orange - Triangle
    }
    class_names = {0: 'Circle', 1: 'Square', 2: 'Triangle'}
    
    # Draw ground truth boxes
    if 'boxes' in ground_truth and len(ground_truth['boxes']) > 0:
        gt_boxes = ground_truth['boxes'].cpu()
        gt_labels = ground_truth['labels'].cpu()
        
        for box, label in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            
            rect = patches.Rectangle((x1, y1), width, height, 
                                   linewidth=3, edgecolor='lime', 
                                   facecolor='none', linestyle='--')
            ax.add_patch(rect)
            ax.text(x1, y1-5, f'GT: {class_names.get(label.item(), "Unknown")}', 
                   color='lime', fontsize=10, weight='bold', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    # Draw prediction boxes
    if 'boxes' in predictions and len(predictions['boxes']) > 0:
        pred_boxes = predictions['boxes'].cpu()
        pred_scores = predictions['scores'].cpu()
        pred_labels = predictions['labels'].cpu()
        
        print(f"Drawing {len(pred_boxes)} prediction boxes...")
        
        for i, (box, score, label) in enumerate(zip(pred_boxes, pred_scores, pred_labels)):
            print(f"  Box {i}: score={score:.3f}, label={label}, coords={box.tolist()}")
            
            if score < 0.1:
                print(f"    Skipped due to low score")
                continue
                
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            
            if width <= 0 or height <= 0:
                print(f"    Skipped due to invalid size: {width}x{height}")
                continue
            
            print(f"    Drawing box at [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
            
            # draw prediction box
            color = class_colors.get(label.item(), '#FFFF00')
            rect = patches.Rectangle((x1, y1), width, height, 
                                   linewidth=2, edgecolor=color, 
                                   facecolor='none', linestyle='-')
            ax.add_patch(rect)
            ax.text(x1, y1-5, f'PRED: {class_names.get(label.item(), "Unknown")}: {score:.2f}', 
                   color=color, fontsize=9, weight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    ax.set_title('Detection Results (Green Dashed: GT, Colored Solid: Predictions)', fontsize=12)
    ax.axis('off')
    
    # ensure directory exists and save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # remove overwrite parameter
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved visualization to: {save_path}")

def visualize_features(model, image, save_dir, image_name):
    """
    Visualize learned features at each scale.
    """
    model.eval()
    
    with torch.no_grad():
        # Forward pass to get intermediate features
        x = model.stem(image.unsqueeze(0))
        scale1_features = model.block2(x)
        scale2_features = model.block3(scale1_features)
        scale3_features = model.block4(scale2_features)
        
        # Create visualization - each scale one image
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Original image
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(image.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(image.device)
        image_vis = image * std + mean
        image_vis = torch.clamp(image_vis, 0, 1)
        image_np = image_vis.permute(1, 2, 0).cpu().numpy()
        
        axes[0].imshow(image_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Scale 1 features (average all channels)
        scale1_avg = scale1_features[0].mean(dim=0).cpu().numpy()
        axes[1].imshow(scale1_avg, cmap='viridis')
        axes[1].set_title('Scale 1 Features (Avg)')
        axes[1].axis('off')
        
        # Scale 2 features (average all channels)
        scale2_avg = scale2_features[0].mean(dim=0).cpu().numpy()
        axes[2].imshow(scale2_avg, cmap='viridis')
        axes[2].set_title('Scale 2 Features (Avg)')
        axes[2].axis('off')
        
        # Scale 3 features (average all channels)
        scale3_avg = scale3_features[0].mean(dim=0).cpu().numpy()
        axes[3].imshow(scale3_avg, cmap='viridis')
        axes[3].set_title('Scale 3 Features (Avg)')
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/features_{image_name}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Feature visualization saved to {save_dir}/features_{image_name}.png")

def visualize_anchor_coverage(anchors, image_size=224, save_dir='results/visualizations/'):
    """
    Visualize anchor coverage for each scale.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    colors = ['red', 'blue', 'green']
    scale_names = ['Scale 1 (56×56)', 'Scale 2 (28×28)', 'Scale 3 (14×14)']
    
    for scale_idx, (anchor, color, name) in enumerate(zip(anchors, colors, scale_names)):
        ax = axes[scale_idx]
        
        # Create a blank image
        ax.set_xlim(0, image_size)
        ax.set_ylim(0, image_size)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # Invert y-axis to match image coordinates
        
        # Plot anchors (sample every 10th anchor to avoid overcrowding)
        anchor_sample = anchor[::10]  # Sample every 10th anchor
        
        for i, anchor_box in enumerate(anchor_sample):
            x1, y1, x2, y2 = anchor_box.cpu().numpy()
            width = x2 - x1
            height = y2 - y1
            
            rect = plt.Rectangle((x1, y1), width, height, 
                               linewidth=0.5, edgecolor=color, 
                               facecolor='none', alpha=0.3)
            ax.add_patch(rect)
        
        ax.set_title(f'{name}\nAnchors: {len(anchor)}')
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/anchor_coverage.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Anchor coverage visualization saved to {save_dir}/anchor_coverage.png")

def analyze_scale_performance(model, dataloader, anchors):
    """Analyze which scales detect which object sizes."""
    # Generate statistics on detection performance per scale
    # Create visualizations showing scale specialization
    model.eval()
    device = next(model.parameters()).device
    
    scale_stats = {
        'scale1': {'total_detections': 0, 'correct_detections': 0, 'object_sizes': []},
        'scale2': {'total_detections': 0, 'correct_detections': 0, 'object_sizes': []},
        'scale3': {'total_detections': 0, 'correct_detections': 0, 'object_sizes': []}
    }
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            predictions = model(images)
            
            for scale_idx, (pred, target) in enumerate(zip(predictions, targets)):
                scale_name = f'scale{scale_idx + 1}'
                
                batch_size = pred.shape[0]
                
                for batch_idx in range(batch_size):
                    if batch_idx < len(targets):
                        target_boxes = targets[batch_idx]['boxes']
                        target_labels = targets[batch_idx]['labels']
                        
                        for box in target_boxes:
                            x1, y1, x2, y2 = box
                            width = x2 - x1
                            height = y2 - y1
                            size = (width * height).sqrt()
                            scale_stats[scale_name]['object_sizes'].append(size.item())
    
    # Calculate statistics
    for scale_name in scale_stats:
        sizes = scale_stats[scale_name]['object_sizes']
        if len(sizes) > 0:
            scale_stats[scale_name]['avg_size'] = np.mean(sizes)
            scale_stats[scale_name]['size_std'] = np.std(sizes)
            scale_stats[scale_name]['min_size'] = np.min(sizes)
            scale_stats[scale_name]['max_size'] = np.max(sizes)
    
    return scale_stats

def simple_nms(boxes, scores, iou_threshold=0.5):
    """NMS implementation"""
    if len(boxes) == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    
    # ensure all tensors are on the same device
    device = boxes.device
    boxes = boxes.to(device)
    scores = scores.to(device)
    
    # sort by scores
    sorted_indices = torch.argsort(scores, descending=True)
    
    keep = []
    while len(sorted_indices) > 0:
        current_idx = sorted_indices[0]
        keep.append(current_idx.item())  # convert to Python int
        
        if len(sorted_indices) == 1:
            break
            
        # compute IoU with remaining boxes
        current_box = boxes[current_idx:current_idx+1]
        remaining_boxes = boxes[sorted_indices[1:]]
        
        # use existing compute_iou function
        ious = compute_iou(current_box, remaining_boxes).squeeze(0)
        
        # keep boxes with IoU below threshold
        keep_mask = ious < iou_threshold
        sorted_indices = sorted_indices[1:][keep_mask]
    
    # create result tensor
    if keep:
        return torch.tensor(keep, dtype=torch.long, device=device)
    else:
        return torch.empty(0, dtype=torch.long, device=device)

def evaluate_model(model, dataloader, device, save_dir='results/'):
    """Evaluate the model and generate visualizations."""
    model.eval()
    
    # Generate anchors
    feature_map_sizes = [(56, 56), (28, 28), (14, 14)]
    anchor_scales = [(16, 24, 32), (48, 64, 96), (96, 128, 192)]
    anchors = generate_anchors(feature_map_sizes, anchor_scales)
    anchors = [anchor.to(device) for anchor in anchors]
    
    # create feature visualization directory
    feature_viz_dir = os.path.join(save_dir, 'feature_visualizations')
    os.makedirs(feature_viz_dir, exist_ok=True)
    
    # visualize anchor coverage
    visualize_anchor_coverage(anchors, save_dir=save_dir)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    viz_dir = os.path.join(save_dir, 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Collect all predictions and ground truths for AP calculation
    all_predictions = []
    all_ground_truths = []
    
    print("Evaluating model...")
    total_images = 0
    max_images = 10
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            if total_images >= max_images:
                break
                
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Get predictions
            predictions = model(images)
            
            # Process each image in the batch
            for img_idx, (image, target) in enumerate(zip(images, targets)):
                if total_images >= max_images:
                    break
                    
                total_images += 1
                
                # visualize features
                image_name = f'batch{batch_idx}_img{img_idx}'
                visualize_features(model, image, feature_viz_dir, image_name)
                
                # Convert predictions to detection format
                pred_boxes = []
                pred_scores = []
                pred_labels = []
                
                # Process each scale
                for scale_idx, pred in enumerate(predictions):
                    batch_pred = pred[img_idx]  # [num_anchors * (5 + num_classes), H, W]
                    
                    # Reshape and extract predictions
                    batch_pred = batch_pred.permute(1, 2, 0)  # [H, W, num_anchors * (5 + num_classes)]
                    h, w, _ = batch_pred.shape
                    batch_pred = batch_pred.reshape(h * w, -1)  # [H*W, num_anchors * (5 + num_classes)]
                    
                    # Get corresponding anchors
                    scale_anchors = anchors[scale_idx]
                    
                    # Process each anchor
                    for anchor_idx in range(3):  # num_anchors = 3
                        start_idx = anchor_idx * (5 + 3)  # 5 + num_classes
                        
                        # Extract predictions for this anchor
                        bbox_pred = batch_pred[:, start_idx:start_idx+4]  # [H*W, 4]
                        obj_pred = batch_pred[:, start_idx+4:start_idx+5]  # [H*W, 1]
                        cls_pred = batch_pred[:, start_idx+5:start_idx+8]  # [H*W, 3]
                        
                        # Apply sigmoid to objectness
                        obj_scores = torch.sigmoid(obj_pred.squeeze(-1))  # [H*W]
                        
                        # Apply softmax to class predictions
                        cls_scores = torch.softmax(cls_pred, dim=-1)  # [H*W, 3]
                        max_cls_scores, cls_labels = torch.max(cls_scores, dim=-1)  # [H*W]
                        
                        # Filter by confidence threshold
                        conf_threshold = 0.5
                        conf_mask = obj_scores > conf_threshold
                        
                        if conf_mask.sum() == 0:
                            continue
                        
                        # Get confident predictions
                        conf_indices = torch.where(conf_mask)[0]
                        conf_obj_scores = obj_scores[conf_indices]
                        conf_cls_scores = max_cls_scores[conf_indices]
                        conf_cls_labels = cls_labels[conf_indices]
                        conf_bbox_pred = bbox_pred[conf_indices]
                        
                        # Decode bbox predictions
                        for i, spatial_idx in enumerate(conf_indices):
                            # Get corresponding anchor
                            anchor_idx_global = spatial_idx * 3 + anchor_idx
                            
                            if anchor_idx_global >= len(scale_anchors):
                                continue
                                
                            anchor = scale_anchors[anchor_idx_global]
                            
                            # Decode bbox
                            tx, ty, tw, th = conf_bbox_pred[i]
                            ax1, ay1, ax2, ay2 = anchor
                            
                            # Calculate anchor center and dimensions
                            aw = ax2 - ax1
                            ah = ay2 - ay1
                            ax_center = (ax1 + ax2) / 2
                            ay_center = (ay1 + ay2) / 2
                            
                            # Decode predicted box
                            bx_center = tx * aw + ax_center
                            by_center = ty * ah + ay_center
                            bw = aw * torch.exp(tw)
                            bh = ah * torch.exp(th)
                            
                            # Convert to [x1, y1, x2, y2]
                            x1 = bx_center - bw / 2
                            y1 = by_center - bh / 2
                            x2 = bx_center + bw / 2
                            y2 = by_center + bh / 2
                            
                            # limit within image range
                            x1 = torch.clamp(x1, 0, 223)  # 從 224 改為 223
                            y1 = torch.clamp(y1, 0, 223)  # 從 224 改為 223
                            x2 = torch.clamp(x2, 0, 223)  # 從 224 改為 223
                            y2 = torch.clamp(y2, 0, 223)  # 從 224 改為 223
                            
                            # Calculate final score
                            final_score = conf_obj_scores[i] * conf_cls_scores[i]
                            
                            # Add to predictions
                            pred_boxes.append(torch.tensor([x1, y1, x2, y2]))
                            pred_scores.append(final_score)
                            pred_labels.append(conf_cls_labels[i])
                
                # ensure all tensors are on the same device before NMS
                if len(pred_boxes) > 0:
                    pred_boxes = torch.stack(pred_boxes).to(device)
                    pred_scores = torch.stack(pred_scores).to(device)
                    pred_labels = torch.stack(pred_labels).to(device)
                    
                    # add debug information before NMS
                    print(f"Before NMS: {len(pred_boxes)} predictions")
                    print(f"Prediction scores: {pred_scores.tolist()}")
                    
                    # use all predictions without NMS
                    print(f"Using all {len(pred_boxes)} predictions without NMS")
                    
                    # Store predictions
                    pred_dict = {
                        'boxes': pred_boxes,
                        'scores': pred_scores,
                        'labels': pred_labels
                    }
                else:
                    pred_dict = {
                        'boxes': torch.empty(0, 4, device=device),
                        'scores': torch.empty(0, device=device),
                        'labels': torch.empty(0, dtype=torch.long, device=device)
                    }
                
                all_predictions.append(pred_dict)
                all_ground_truths.append(target)
                
                # Visualize
                save_path = os.path.join(viz_dir, f'detection_batch{batch_idx}_img{img_idx}.png')
                visualize_detections(image, pred_dict, target, save_path)
                
                # compute IoU between predictions and ground truths
                if len(pred_boxes) > 0 and len(target['boxes']) > 0:
                    ious = compute_iou(pred_boxes, target['boxes'])
                    print(f"IoU matrix shape: {ious.shape}")
                    print(f"Max IoU: {ious.max():.3f}")
    
    print(f"Processed {total_images} images for visualization")
    
    # Calculate AP for each class
    class_names = {0: 'Circle', 1: 'Square', 2: 'Triangle'}  # correct class mapping
    ap_results = {}
    
    for class_id, class_name in class_names.items():
        class_predictions = []
        class_ground_truths = []
        
        for pred, gt in zip(all_predictions, all_ground_truths):
            # Filter by class
            if len(pred['boxes']) > 0:
                # ensure pred['labels'] is in cpu
                pred_labels_cpu = pred['labels'].cpu()
                class_mask = (pred_labels_cpu == class_id)
                if class_mask.sum() > 0:
                    class_pred = {
                        'boxes': pred['boxes'].cpu()[class_mask],  # move to cpu, then index
                        'scores': pred['scores'].cpu()[class_mask],  # move to cpu, then index
                        'labels': pred_labels_cpu[class_mask]  # use index labels in cpu
                    }
                    class_predictions.append(class_pred)
                else:
                    class_predictions.append({'boxes': torch.empty(0, 4), 'scores': torch.empty(0), 'labels': torch.empty(0, dtype=torch.long)})
            else:
                class_predictions.append({'boxes': torch.empty(0, 4), 'scores': torch.empty(0), 'labels': torch.empty(0, dtype=torch.long)})
            
            if len(gt['boxes']) > 0:
                gt_labels_cpu = gt['labels'].cpu()
                class_mask = (gt_labels_cpu == class_id)
                if class_mask.sum() > 0:
                    class_gt = {
                        'boxes': gt['boxes'].cpu()[class_mask],  # move to cpu, then index
                        'labels': gt_labels_cpu[class_mask]  # use index labels in cpu
                    }
                    class_ground_truths.append(class_gt)
                else:
                    class_ground_truths.append({'boxes': torch.empty(0, 4), 'labels': torch.empty(0, dtype=torch.long)})
            else:
                class_ground_truths.append({'boxes': torch.empty(0, 4), 'labels': torch.empty(0, dtype=torch.long)})
        
        # Calculate AP for this class
        class_ap = 0.0
        for pred, gt in zip(class_predictions, class_ground_truths):
            ap = compute_ap(pred, gt)
            class_ap += ap
        
        class_ap /= len(class_predictions)
        ap_results[class_name] = class_ap
        print(f"AP for {class_name}: {class_ap:.4f}")
    
    # Analyze scale performance
    print("Analyzing scale performance...")
    scale_stats = analyze_scale_performance(model, dataloader, anchors)
    
    # Save evaluation results
    eval_results = {
        'ap_results': ap_results,
        'scale_stats': scale_stats,
        'total_images_evaluated': total_images
    }
    
    with open(os.path.join(save_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    print(f"Evaluation results saved to {save_dir}/evaluation_results.json")
    print(f"Visualizations saved to {viz_dir}/")
    return eval_results

def main():
    parser = argparse.ArgumentParser(description='Evaluate object detection model')
    parser.add_argument('--model_path', type=str, default='results/best_model.pth', help='Path to model for evaluation')
    parser.add_argument('--data_dir', type=str, default='../datasets/detection', help='Path to dataset directory')
    parser.add_argument('--save_dir', type=str, default='results', help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model for evaluation...")
    model = MultiScaleDetector().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    
    # Create dataloader for evaluation
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_img_dir = os.path.join(args.data_dir, 'val')
    val_annotation_file = os.path.join(args.data_dir, 'val_annotations.json')
    val_dataset = ShapeDetectionDataset(val_img_dir, val_annotation_file, transform)
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    # Evaluate model
    eval_results = evaluate_model(model, val_dataloader, device, args.save_dir)

if __name__ == '__main__':
    main()