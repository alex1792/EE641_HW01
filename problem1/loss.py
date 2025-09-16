import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import match_anchors_to_targets

class DetectionLoss(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        
        # Loss weights
        self.objectness_loss_weight = 1.0
        self.classification_loss_weight = 1.0
        self.localization_loss_weight = 2.0
        
        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.smooth_l1_loss = nn.SmoothL1Loss()
        
    def forward(self, predictions, targets, anchors):
        """
        Compute multi-task loss.
        
        Args:
            predictions: List of tensors from each scale
            targets: List of dicts with 'boxes' and 'labels' for each image
            anchors: List of anchor tensors for each scale
            
        Returns:
            loss_dict: Dict containing:
                - loss_obj: Objectness loss
                - loss_cls: Classification loss  
                - loss_loc: Localization loss
                - loss_total: Weighted sum
        """
        total_obj_loss = 0.0
        total_cls_loss = 0.0
        total_loc_loss = 0.0
        total_batches = 0

        # For each prediction scale:
        for scale_idx, (prediction, anchor) in enumerate(zip(predictions, anchors)):
            batch_size = prediction.shape[0]
            h, w = prediction.shape[2:]
            total_batches += batch_size

            # Reshape prediction to [batch, num_anchors, (5 + num_classes), h, w]
            prediction = prediction.reshape(batch_size, 3, 5 + self.num_classes, h, w)

            # Split prediction into objectness, classification, and localization
            bbox_pred = prediction[:, :, :4]  # [batch, 3, 4, h, w]
            obj_pred = prediction[:, :, 4:5]  # [batch, 3, 1, h, w]
            cls_pred = prediction[:, :, 5:]   # [batch, 3, num_classes, h, w]

            for batch_idx in range(batch_size):
                target = targets[batch_idx]
                target_boxes = target['boxes']
                target_labels = target['labels']

                if len(target_boxes) == 0:
                    # If no targets, compute objectness loss for all negative samples
                    obj_target = torch.zeros_like(obj_pred[batch_idx])
                    obj_loss = self.bce_loss(obj_pred[batch_idx], obj_target)
                    total_obj_loss += obj_loss
                    continue

                # Step 1: Match anchors to targets
                matched_labels, matched_boxes, pos_mask, neg_mask = match_anchors_to_targets(
                    anchor, target_boxes, target_labels
                )
                
                # Step 2: Compute objectness loss (BCE)
                # Reshape to match anchor order: [num_anchors * h * w]
                obj_pred_flat = obj_pred[batch_idx].permute(1, 2, 3, 0).contiguous().reshape(-1)
                obj_target_flat = torch.zeros_like(obj_pred_flat)
                
                # Set positive anchors to 1
                obj_target_flat[pos_mask] = 1.0
                obj_loss = self.bce_loss(obj_pred_flat, obj_target_flat)
                total_obj_loss += obj_loss

                # Step 3: Compute classification loss (CE) for positive anchors
                if pos_mask.sum() > 0:
                    cls_pred_flat = cls_pred[batch_idx].permute(1, 2, 3, 0).contiguous().reshape(-1, self.num_classes)
                    cls_loss = self.ce_loss(cls_pred_flat[pos_mask], matched_labels[pos_mask])
                    total_cls_loss += cls_loss
                
                # Step 4: Compute localization loss (Smooth L1) for positive anchors
                if pos_mask.sum() > 0:
                    loc_target = matched_boxes[pos_mask]
                    matched_anchors = anchor[pos_mask]
                    
                    # Convert target boxes to relative offsets
                    anchor_centers_x = (matched_anchors[:, 0] + matched_anchors[:, 2]) / 2
                    anchor_centers_y = (matched_anchors[:, 1] + matched_anchors[:, 3]) / 2
                    anchor_widths = matched_anchors[:, 2] - matched_anchors[:, 0]
                    anchor_heights = matched_anchors[:, 3] - matched_anchors[:, 1]
                    
                    target_centers_x = (loc_target[:, 0] + loc_target[:, 2]) / 2
                    target_centers_y = (loc_target[:, 1] + loc_target[:, 3]) / 2
                    target_widths = loc_target[:, 2] - loc_target[:, 0]
                    target_heights = loc_target[:, 3] - loc_target[:, 1]
                    
                    # Calculate relative offsets
                    tx = (target_centers_x - anchor_centers_x) / anchor_widths
                    ty = (target_centers_y - anchor_centers_y) / anchor_heights
                    tw = torch.log(target_widths / anchor_widths)
                    th = torch.log(target_heights / anchor_heights)
                    
                    loc_target_encoded = torch.stack([tx, ty, tw, th], dim=1)
                    
                    # Predicted offsets - reshape to match anchor order
                    bbox_pred_flat = bbox_pred[batch_idx].permute(1, 2, 3, 0).contiguous().reshape(-1, 4)
                    loc_pred = bbox_pred_flat[pos_mask]
                    
                    loc_loss = self.smooth_l1_loss(loc_pred, loc_target_encoded)
                    total_loc_loss += loc_loss

                # Step 5: Apply hard negative mining (3:1 ratio)
                if neg_mask.sum() > 0 and pos_mask.sum() > 0:
                    cls_pred_flat = cls_pred[batch_idx].permute(1, 2, 3, 0).contiguous().reshape(-1, self.num_classes)
                    
                    # Use classification loss as difficulty measure
                    with torch.no_grad():
                        neg_cls_pred = cls_pred_flat[neg_mask]
                        neg_cls_loss = F.cross_entropy(neg_cls_pred, 
                                                     torch.zeros(len(neg_cls_pred), dtype=torch.long, device=neg_cls_pred.device), 
                                                     reduction='none')
                    
                    # Apply hard negative mining
                    selected_neg_mask = self.hard_negative_mining(neg_cls_loss, pos_mask, neg_mask, ratio=3)

                    if selected_neg_mask.sum() > 0:
                        neg_targets = torch.zeros(selected_neg_mask.sum(), dtype=torch.long, device=cls_pred.device)
                        selected_neg_cls_loss = self.ce_loss(cls_pred_flat[selected_neg_mask], neg_targets)
                        total_cls_loss += selected_neg_cls_loss
        
        # Compute average losses
        avg_obj_loss = total_obj_loss / total_batches
        avg_cls_loss = total_cls_loss / total_batches
        avg_loc_loss = total_loc_loss / total_batches

        # Compute total weighted loss
        total_loss = (self.objectness_loss_weight * avg_obj_loss + 
                     self.classification_loss_weight * avg_cls_loss + 
                     self.localization_loss_weight * avg_loc_loss)

        return {
            'loss_obj': avg_obj_loss,
            'loss_cls': avg_cls_loss,
            'loss_loc': avg_loc_loss,
            'loss_total': total_loss,
        }

    def hard_negative_mining(self, neg_loss, pos_mask, neg_mask, ratio=3):
        """
        Select hard negative examples.
        
        Args:
            loss: Loss values for all anchors
            pos_mask: Boolean mask for positive anchors
            neg_mask: Boolean mask for negative anchors
            ratio: Negative to positive ratio
            
        Returns:
            selected_neg_mask: Boolean mask for selected negatives
        """
        num_pos = pos_mask.sum()
        num_neg = neg_mask.sum()

        if num_neg == 0 or num_pos == 0:
            return torch.zeros_like(neg_mask)

        # Calculate number of negatives to select
        num_select = min(num_neg, num_pos * ratio)
        
        # Select hardest negatives (highest loss)
        _, indices = torch.topk(neg_loss, num_select)
        
        # Create selected negative mask
        selected_neg_mask = torch.zeros_like(neg_mask)
        neg_indices = torch.where(neg_mask)[0]
        selected_neg_mask[neg_indices[indices]] = True

        return selected_neg_mask