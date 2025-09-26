import os
import cv2
import numpy as np

# Paths to image directories
BASE_DIR = "dataset/images/"
OUTPUT_DIR = "dataset/preprocessed/"
SUBSETS = ["train", "val", "test"]

# Noise parameters
NOISE_TYPES = ["gaussian", "salt_and_pepper"]

def add_noise(image, noise_type="gaussian"):
    """Add noise to an image."""
    if noise_type == "gaussian":
        mean = 0
        stddev = 25
        gauss = np.random.normal(mean, stddev, image.shape).astype(np.float32)
        noisy = cv2.add(image.astype(np.float32), gauss)
    elif noise_type == "salt_and_pepper":
        prob = 0.02
        noisy = image.copy()
        # Add salt noise
        num_salt = int(prob * image.size * 0.5)
        salt_coords = [np.random.randint(0, i, num_salt) for i in image.shape]
        noisy[salt_coords[0], salt_coords[1], salt_coords[2]] = 255  # Add salt noise
        # Add pepper noise
        num_pepper = int(prob * image.size * 0.5)
        pepper_coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
        noisy[pepper_coords[0], pepper_coords[1], pepper_coords[2]] = 0  # Add pepper noise
    else:
        raise ValueError("Unsupported noise type.")
    return np.clip(noisy, 0, 255).astype(np.uint8)

def preprocess_images():
    """Process images and create noisy versions."""
    for subset in SUBSETS:
        input_dir = os.path.join(BASE_DIR, subset)
        output_dir = os.path.join(OUTPUT_DIR, subset)
        os.makedirs(output_dir, exist_ok=True)

        for img_name in os.listdir(input_dir):
            img_path = os.path.join(input_dir, img_name)
            image = cv2.imread(img_path, cv2.IMREAD_COLOR)

            if image is None:
                print(f"Warning: Failed to load image {img_path}. Skipping...")
                continue  # Skip to the next image

            # Resize to 256x256 (or any size you prefer)
            image = cv2.resize(image, (256, 256))

            # Save clean image (already in [0, 255])
            clean_path = os.path.join(output_dir, f"clean_{img_name}")
            cv2.imwrite(clean_path, image)

            # Add and save noisy versions
            for noise_type in NOISE_TYPES:
                noisy_image = add_noise(image, noise_type)
                noisy_path = os.path.join(output_dir, f"noisy_{noise_type}_{img_name}")
                cv2.imwrite(noisy_path, noisy_image)

if __name__ == "__main__":
    # Optional: Delete previous processed folder (be careful before deleting!)
    if os.path.exists(OUTPUT_DIR):
        print(f"Deleting existing {OUTPUT_DIR} folder...")
        for subset in SUBSETS:
            subset_dir = os.path.join(OUTPUT_DIR, subset)
            if os.path.exists(subset_dir):
                for file in os.listdir(subset_dir):
                    os.remove(os.path.join(subset_dir, file))
                os.rmdir(subset_dir)
    
    preprocess_images()
    print(f"Preprocessed images saved to {OUTPUT_DIR}")
