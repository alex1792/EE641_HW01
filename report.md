# Report
## Problem 1
- How different scales specialize for different object sizes?
    - Scale 1 (56 x 56): higher resolution features, which is suitable for smaller object detection (circle: 16-32 pixels)
    - Scale 2 (28 x 28): mid resolution features, which is suitable for medium size object detection (square: 48-96 pixels)
    - Scale 3 (14 x 14): low resolution features, which is good for large object detection (triangle: 96-192 pixels)
---
- The effect of anchor scales on detection performance
    - Anchor scales are designed based on dataset analysis results:
        - Circle: 16-32 pixels → Scale 1 anchors: [16, 24, 32]
        - Square: 48-96 pixels → Scale 2 anchors: [48, 64, 96]
        - Triangle: 96-192 pixels → Scale 3 anchors: [96, 128, 192]
    - Key factors affecting detection performance:
        - IoU matching: Anchors with IoU > 0.3 with ground truth become positive samples
        - Coverage range: Anchors must fully cover the object size distribution
        - Anchor density: Each scale needs sufficient anchor density for effective matching
        - Aspect ratio: All anchors use 1:1 aspect ratio for simplicity
    - Consequences of improper design:
        - Detection failure for objects outside anchor size range
        - Multi-class confusion when anchors overlap between classes
        - Decreased Average Precision (AP) due to poor anchor matching
    - Performance impact:
        - Well-designed anchors lead to better IoU matching and higher AP
        - Poor anchor design results in missed detections and false positives
---
- visualization of the learned features at each scale
    ![image](./problem1/results/feature_visualizations/features_batch0_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch1_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch2_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch3_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch4_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch5_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch6_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch7_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch8_img0.png)
    ![image](./problem1/results/feature_visualizations/features_batch9_img0.png)
---
I think my model needs to be tuned since I found that the prediction boxes are not accurate. Likewise, the model is not good at detecting small and medium size objects. I believe hyper-parameters adjustment would be a good way to tackle the issue. Maybe try higher # of epoch, smaller learning rate, and different optimizer.
---

## Problem 2
- PCK Curves at thresholds [0.05, 0.1, 0.15, 0.2]

![image](./problem2/results/visualizations/pck_comparison.png)
---

- Reasons why heatmap performs better than regression
    - Network Architecture: Heatmap preserves all spatial information. On the other hand, RegressionNet use GlobalAvgPooling to preserve the overall features, which losses spatial information.
    - Skip Connectinos: When the model goes deeper, it will lose spatial information. By using skip connections, the decoder can use the output from encoder, which provide more spatial information. In this way, it assists the model to reconstruct the feature from it's scale.
---

- Effect of Sigma and resolution
    - Sigma: lower sigma has lower loss, vice versa. The reason that cause this result is because of the heatmap and MSE Loss. 
        - Heatmap: If the sigma is 1, only the center would be 1, and the rest of the elements are 0. However, for sigma = 4, the center is 1, and the other elements are non-zero. This will make the prediction more ambiguous since there are more points that have the probability to be keypoints.
        - MSE Loss: Loss is defined by (prediction[i, j] - ground_truth[i, j])^2. For sigma = 1, most of the element in ground_truth is 0. On the other hand, when sigma = 4, more elements are non-zero in ground_truth.
---

- Sample of learned heatmap and failure case
    - heatmap
        ![image](./problem2/results/visualizations/heatmap_sample_1.png)
    - failure case
        ![image](./problem2/results/failure_cases/heatmap_success_regression_fail_regression_0.png)
---