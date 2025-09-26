import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
from PIL import Image
from tqdm import tqdm

# Define the Denoising Autoencoder (U-Net) Model
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# Dataset for Denoising
class DenoisingDataset(Dataset):
    def __init__(self, reference_image_path, noisy_image_path, transform=None):
        self.reference_image_path = reference_image_path
        self.noisy_image_path = noisy_image_path
        self.transform = transform

        # Filter only image files
        self.reference_images = sorted([f for f in os.listdir(reference_image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        self.noisy_images = sorted([f for f in os.listdir(noisy_image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])

    def __len__(self):
        return len(self.noisy_images)

    def __getitem__(self, idx):
        # Get the corresponding noisy and reference image
        noisy_image_name = self.noisy_images[idx]
        reference_image_name = noisy_image_name.split('_')[0] + '.bmp'  # Assuming matching names like i01.bmp for i01_14_3.bmp
        
        noisy_image_path = os.path.join(self.noisy_image_path, noisy_image_name)
        reference_image_path = os.path.join(self.reference_image_path, reference_image_name)

        # Open images
        noisy_image = Image.open(noisy_image_path).convert('RGB')
        reference_image = Image.open(reference_image_path).convert('RGB')

        if self.transform:
            noisy_image = self.transform(noisy_image)
            reference_image = self.transform(reference_image)

        return noisy_image, reference_image  # Return noisy image and clean reference

# Hyperparameters and Settings
IMAGE_SIZE = (128, 128)  # Resize images to 128x128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 20  # You may want to train for more epochs

# Image Transformations
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
])

# Paths to the noisy and reference (clean) images
reference_image_path = r"C:\Users\amana\OneDrive\Desktop\Proj\BTP\dataset\tid2013\reference_images"
noisy_image_path = r"C:\Users\amana\OneDrive\Desktop\Proj\BTP\dataset\tid2013\distorted_images"

# Create Dataset and DataLoader
dataset = DenoisingDataset(reference_image_path, noisy_image_path, transform)
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Initialize the model, loss function, and optimizer
model = DenoisingAutoencoder().to(DEVICE)
criterion = nn.MSELoss()  # Mean Squared Error loss for regression tasks like denoising
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training Loop
def train_model(model, train_loader, criterion, optimizer, epochs=EPOCHS):
    model.train()  # Set the model to training mode
    for epoch in range(epochs):
        running_loss = 0.0
        for noisy_images, clean_images in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            noisy_images, clean_images = noisy_images.to(DEVICE), clean_images.to(DEVICE)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(noisy_images)

            # Compute the loss
            loss = criterion(outputs, clean_images)
            running_loss += loss.item()

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

        # Print loss for each epoch
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(train_loader):.4f}")

    # Save the trained model
    torch.save(model.state_dict(), 'denoising_model_trained.pth')
    print("Model saved as 'denoising_model_trained.pth'.")

# Train the model
train_model(model, train_loader, criterion, optimizer, epochs=EPOCHS)
