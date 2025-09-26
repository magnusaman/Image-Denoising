import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torchvision import transforms
from PIL import Image
from train_denoising_model import DenoisingAutoencoder, IMAGE_SIZE, DEVICE

# Load the trained model
MODEL_PATH = "denoising_model.pth"
model = DenoisingAutoencoder().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# Transform for resizing and converting image to tensor
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
])

# Denoising function
def denoise_and_evaluate(image_path, reference_path):
    # Load noisy and reference (clean) images
    noisy_image = Image.open(image_path).convert("RGB")
    reference_image = Image.open(reference_path).convert("RGB")

    # Transform images to tensors
    noisy_tensor = transform(noisy_image).unsqueeze(0).to(DEVICE)
    reference_tensor = transform(reference_image).unsqueeze(0).to(DEVICE)

    # Perform denoising
    with torch.no_grad():
        denoised_tensor = model(noisy_tensor)

    # Convert tensors to numpy arrays (scale to 0-255 for PSNR and SSIM)
    reference_image_np = reference_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    noisy_image_np = noisy_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    denoised_image_np = denoised_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # Scale to 0-255 (if required by metrics)
    reference_image_np = (reference_image_np * 255).astype(np.uint8)
    noisy_image_np = (noisy_image_np * 255).astype(np.uint8)
    denoised_image_np = (denoised_image_np * 255).astype(np.uint8)

    # Calculate PSNR
    psnr_value = psnr(reference_image_np, denoised_image_np, data_range=255)

    # Get the image dimensions
    height, width = reference_image_np.shape[:2]

    # Only calculate SSIM if the image is large enough (at least 7x7)
    if height >= 7 and width >= 7:
        min_dimension = min(height, width)  # Get the smallest dimension of the image
        win_size = min(min_dimension, 7)  # Use at most 7 for the win_size
        if win_size % 2 == 0:
            win_size -= 1

        # Calculate SSIM
        try:
            ssim_value = ssim(reference_image_np, denoised_image_np, multichannel=True, data_range=255, win_size=win_size)
        except ValueError as e:
            print(f"SSIM calculation error: {e}")
            ssim_value = None
    else:
        print("Warning: Image is too small for SSIM calculation.")
        ssim_value = None

    return psnr_value, ssim_value

# Paths to the noisy and reference (clean) images
noisy_image_path = r"C:\Users\amana\OneDrive\Desktop\Proj\BTP\dataset\tid2013\test\distortion_10\i18_10_5.bmp"
reference_image_path = r"C:\Users\amana\OneDrive\Desktop\Proj\BTP\dataset\tid2013\output\denoised_image.png"

# Evaluate the model
psnr_value, ssim_value = denoise_and_evaluate(noisy_image_path, reference_image_path)

# Print the results
print(f"PSNR: {psnr_value:.2f}")
if ssim_value is not None:
    print(f"SSIM: {ssim_value:.4f}")
else:
    print("SSIM calculation skipped due to small image size.")
