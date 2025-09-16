import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os

class ShapeDetectionDataset(Dataset):
    def __init__(self, image_dir, annotation_file, transform=None):
        """
        Initialize the dataset.
        
        Args:
            image_dir: Path to directory containing images
            annotation_file: Path to COCO-style JSON annotations
            transform: Optional transform to apply to images
        """
        self.image_dir = image_dir
        self.transform = transform
        
        # Load and parse annotations
        with open(annotation_file, 'r') as f:
            self.coco_data = json.load(f)

        # Store image paths and corresponding annotations
        self.image_id_to_info = {img['id']: img for img in self.coco_data['images']}
        self.image_id_to_annotations = {}

        # group annotations by image_id
        for anno in self.coco_data['annotations']:
            image_id = anno['image_id']
            if image_id not in self.image_id_to_annotations:
                self.image_id_to_annotations[image_id] = []
            self.image_id_to_annotations[image_id].append(anno)

        # create a list of image ids as index
        self.image_ids = list(self.image_id_to_info.keys())
    
    def __len__(self):
        """Return the total number of samples."""
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        """
        Return a sample from the dataset.
        
        Returns:
            image: Tensor of shape [3, H, W]
            targets: Dict containing:
                - boxes: Tensor of shape [N, 4] in [x1, y1, x2, y2] format
                - labels: Tensor of shape [N] with class indices (0, 1, 2)
        """
        image_id = self.image_ids[idx]
        image_info = self.image_id_to_info[image_id]

        # load image
        image_path = os.path.join(self.image_dir, image_info['file_name'])
        image = Image.open(image_path).convert('RGB')

        # load annotations
        annotations = self.image_id_to_annotations[image_id]

        # extrac boxes and labels
        boxes = []
        labels = []
        for anno in annotations:
            boxes.append(anno['bbox'])
            labels.append(anno['category_id'])

        # transform to tensor
        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        
        if self.transform:
            image = self.transform(image)
        
        # wrap into target dictionary
        # boxes is in [[x1, y1, x2, y2], [x1, y1, x2, y2], ...] format
        # labels is in [0, 1, 2, ...] format
        targets = {
            'boxes': boxes,
            'labels': labels,
        }

        return image, targets

def collate_fn(batch):
    """
    Handle with variable number of objects per image in a batch.

    For example, in a batch, image_1 might have 3 objects, image_2 might have 2 objects, ...
    Under the circumstances, DataLoader can not stack them into a single tensor. We have to use the same size.
    """
    images, targets = zip(*batch)
    images = torch.stack(images, 0)
    return images, list(targets)