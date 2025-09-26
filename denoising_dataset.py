import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class DenoisingDataset(Dataset):
    def __init__(self, root_dir, subset="train", transform=None):
        """
        Args:
            root_dir (str): Directory with all the images.
            subset (str): Subset of the dataset ('train', 'val', 'test').
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.subset = subset
        self.transform = transform
        self.noisy_dir = os.path.join(root_dir, "noisy", subset)
        self.clean_dir = os.path.join(root_dir, "clean", subset)
        self.noisy_images = os.listdir(self.noisy_dir)
        
    def __len__(self):
        return len(self.noisy_images)

    def __getitem__(self, idx):
        noisy_img_name = self.noisy_images[idx]
        noisy_img_path = os.path.join(self.noisy_dir, noisy_img_name)
        clean_img_path = os.path.join(self.clean_dir, noisy_img_name.replace("noisy", "clean"))
        
        noisy_img = cv2.imread(noisy_img_path)
        clean_img = cv2.imread(clean_img_path)
        
        # Convert to RGB (if needed)
        noisy_img = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2RGB)
        clean_img = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            noisy_img = self.transform(noisy_img)
            clean_img = self.transform(clean_img)
        
        return noisy_img, clean_img
