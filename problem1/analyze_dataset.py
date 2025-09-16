# 創建 analyze_dataset.py
import json
import numpy as np
import matplotlib.pyplot as plt

def analyze_dataset():
    """Analyze the actual size distribution of objects in the dataset"""
    
    # load train annotations
    with open('../datasets/detection/train_annotations.json', 'r') as f:
        train_data = json.load(f)
    
    # count object sizes
    circle_sizes = []
    square_sizes = []
    triangle_sizes = []
    
    for anno in train_data['annotations']:
        bbox = anno['bbox']  # [x1, y1, x2, y2]
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        size = max(width, height)  # use max side as object size
        
        if anno['category_id'] == 0:  # Circle
            circle_sizes.append(size)
        elif anno['category_id'] == 1:  # Square
            square_sizes.append(size)
        elif anno['category_id'] == 2:  # Triangle
            triangle_sizes.append(size)
    
    # print statistics
    print("=== Dataset object size analysis ===")
    print(f"Circle sizes: min={min(circle_sizes):.1f}, max={max(circle_sizes):.1f}, mean={np.mean(circle_sizes):.1f}")
    print(f"Square sizes: min={min(square_sizes):.1f}, max={max(square_sizes):.1f}, mean={np.mean(square_sizes):.1f}")
    print(f"Triangle sizes: min={min(triangle_sizes):.1f}, max={max(triangle_sizes):.1f}, mean={np.mean(triangle_sizes):.1f}")
    
    return circle_sizes, square_sizes, triangle_sizes

if __name__ == '__main__':
    analyze_dataset()
