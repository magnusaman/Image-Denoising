import os
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from train_denoising_model import DenoisingAutoencoder, IMAGE_SIZE, DEVICE

# Paths
MODEL_PATH = "denoising_model.pth"
DATASET_DIR = "dataset/tid2013/all_images"

# Load Model
model = DenoisingAutoencoder().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
])

# Denoising Function
def denoise_image(image_path):
    image = Image.open(image_path).convert("RGB")
    input_image = transform(image).unsqueeze(0).to(DEVICE)
    noisy_image = input_image + 0.1 * torch.randn_like(input_image)
    noisy_image = torch.clip(noisy_image, 0.0, 1.0)

    with torch.no_grad():
        denoised_image = model(noisy_image)

    return input_image.squeeze(0), noisy_image.squeeze(0), denoised_image.squeeze(0)

# Test Images
test_images = [os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) if f.endswith(".bmp")][:5]

# Visualization
def show_images(original, noisy, denoised):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, title in zip(axes, [original, noisy, denoised], ["Original", "Noisy", "Denoised"]):
        ax.imshow(img.permute(1, 2, 0).cpu().numpy())
        ax.set_title(title)
        ax.axis("off")
    plt.show()

for test_image in test_images:
    original, noisy, denoised = denoise_image(test_image)
    show_images(original, noisy, denoised)
