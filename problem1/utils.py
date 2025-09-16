import torch
import numpy as np

def generate_anchors(feature_map_sizes, anchor_scales, image_size=224):
    """
    Generate anchors for multiple feature maps.
    
    Args:
        feature_map_sizes: List of (H, W) tuples for each feature map
        anchor_scales: List of lists, scales for each feature map
        image_size: Input image size
        
    Returns:
        anchors: List of tensors, each of shape [num_anchors, 4]
                 in [x1, y1, x2, y2] format
    """

    anchors = []

    # For each feature map:
    for (h, w), scales in zip(feature_map_sizes, anchor_scales):
        # 1. Create grid of anchor centers
        stride_x = image_size / w
        stride_y = image_size / h

        # calculate center coordinates
        center_x = torch.arange(0, w) * stride_x + stride_x / 2
        center_y = torch.arange(0, h) * stride_y + stride_y / 2

        # create mesh grid
        center_x, center_y = torch.meshgrid(center_x, center_y, indexing='ij')
        centers = torch.stack([center_x.flatten(), center_y.flatten()], dim=1)

        # 2. Generate anchors with specified scales and ratios
        all_anchors = []
        for scale in scales:
            width = scale
            height = scale

            # convert to [x1, y1, x2, y2]
            x1 = centers[:, 0] - width / 2
            y1 = centers[:, 1] - height / 2
            x2 = centers[:, 0] + width / 2
            y2 = centers[:, 1] + height / 2

            anchor = torch.stack([x1, y1, x2, y2], dim=1)
            all_anchors.append(anchor)
        
        
        # model prediction order: [batch, num_anchors * (5 + num_classes), H, W]
        # need to reshape the anchors to [H*W*num_anchors, 4] order
        anchors_stacked = torch.stack(all_anchors, dim=1)  # [H*W, num_anchors, 4]
        anchors_final = anchors_stacked.view(-1, 4)  # [H*W*num_anchors, 4]
        anchors.append(anchors_final)
    
    return anchors



def compute_iou(boxes1, boxes2):
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: Tensor of shape [N, 4]
        boxes2: Tensor of shape [M, 4]
        
    Returns:
        iou: Tensor of shape [N, M]
    """
    # coordinates of boxes1 and boxes2
    x1_1, y1_1, x2_1, y2_1 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    x1_2, y1_2, x2_2, y2_2 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

    # intersection
    x1_inter = torch.max(x1_1.unsqueeze(1), x1_2.unsqueeze(0))
    y1_inter = torch.max(y1_1.unsqueeze(1), y1_2.unsqueeze(0))
    x2_inter = torch.min(x2_1.unsqueeze(1), x2_2.unsqueeze(0))
    y2_inter = torch.min(y2_1.unsqueeze(1), y2_2.unsqueeze(0))

    # intersection area
    inter_area = (x2_inter - x1_inter).clamp(0) * (y2_inter - y1_inter).clamp(0)

    # compute area 
    area1 = (x2_1 - x1_1).clamp(0) * (y2_1 - y1_1).clamp(0)
    area2 = (x2_2 - x1_2).clamp(0) * (y2_2 - y1_2).clamp(0)

    # union
    union_area = area1.unsqueeze(1) + area2.unsqueeze(0) - inter_area

    # intersection over union
    iou = inter_area / union_area

    return iou

def match_anchors_to_targets(anchors, target_boxes, target_labels, 
                            pos_threshold=0.5, neg_threshold=0.3):
    """
    Match anchors to ground truth boxes.
    
    Args:
        anchors: Tensor of shape [num_anchors, 4]
        target_boxes: Tensor of shape [num_targets, 4]
        target_labels: Tensor of shape [num_targets]
        pos_threshold: IoU threshold for positive anchors
        neg_threshold: IoU threshold for negative anchors
        
    Returns:
        matched_labels: Tensor of shape [num_anchors]
                       (0: background, 1-N: classes)
        matched_boxes: Tensor of shape [num_anchors, 4]
        pos_mask: Boolean tensor indicating positive anchors
        neg_mask: Boolean tensor indicating negative anchors
    """
    # compute iou between anchors and targets
    ious = compute_iou(anchors, target_boxes)

    # find the best match for each anchor
    max_iou, matched_indices = ious.max(dim=1)

    # create mask for possitive and negative anchors
    pos_mask = max_iou >= pos_threshold
    neg_mask = max_iou < neg_threshold

    # create matched labels and boxes
    matched_labels = torch.zeros(len(anchors), dtype=torch.long, device=target_boxes.device)
    matched_boxes = torch.zeros_like(anchors, device=target_boxes.device)

    matched_labels[pos_mask] = target_labels[matched_indices[pos_mask]]
    matched_boxes[pos_mask] = target_boxes[matched_indices[pos_mask]]

    return matched_labels, matched_boxes, pos_mask, neg_mask

