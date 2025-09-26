# Image Denoising using Deep Learning

A Bachelor's Thesis Project (BTP) implementing image denoising using deep learning techniques, specifically U-Net architecture and denoising autoencoders.

## Project Overview

This project focuses on removing noise from images using deep learning models. The implementation includes:

- **U-Net Architecture**: A convolutional neural network with encoder-decoder structure
- **Denoising Autoencoder**: A deep learning model trained to reconstruct clean images from noisy inputs
- **Multiple Noise Types**: Support for Gaussian noise and salt-and-pepper noise
- **Evaluation Metrics**: PSNR (Peak Signal-to-Noise Ratio) and SSIM (Structural Similarity Index)

## Features

- 🧠 Deep learning-based image denoising
- 🔧 Support for multiple noise types (Gaussian, Salt & Pepper)
- 📊 Comprehensive evaluation using PSNR and SSIM metrics
- 🎯 U-Net and Autoencoder architectures
- 📈 Training and testing pipelines
- 🖼️ Image preprocessing and augmentation

## Project Structure

```
├── model.py                    # U-Net model definition
├── train_denoising_model.py    # Training script for denoising autoencoder
├── test_denoising_model.py     # Testing and inference script
├── denoising_dataset.py        # Custom dataset class for denoising
├── preprocess_data.py          # Data preprocessing utilities
├── PSNR_SSIm.py               # Evaluation metrics implementation
├── dataset_setup.py           # Dataset download and setup
├── tid2013_preprocessing.py   # TID2013 dataset preprocessing
└── README.md                  # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/magnusaman/Image-Denoising.git
cd Image-Denoising
```

2. Install required dependencies:
```bash
pip install torch torchvision
pip install opencv-python
pip install scikit-image
pip install pillow
pip install tqdm
pip install kagglehub
```

## Usage

### Training a Model

1. **Setup Dataset**: First, download and prepare your dataset:
```python
python dataset_setup.py
```

2. **Preprocess Data**: Add noise to clean images:
```python
python preprocess_data.py
```

3. **Train Model**: Train the denoising model:
```python
python train_denoising_model.py
```

### Testing and Evaluation

1. **Test Model**: Run inference on test images:
```python
python test_denoising_model.py
```

2. **Evaluate Performance**: Calculate PSNR and SSIM metrics:
```python
python PSNR_SSIm.py
```

## Model Architectures

### U-Net
- Encoder-decoder architecture with skip connections
- Suitable for image-to-image tasks
- Preserves spatial information through skip connections

### Denoising Autoencoder
- Simple encoder-decoder structure
- Trained to reconstruct clean images from noisy inputs
- Uses MSE loss for training

## Dataset

The project uses the TID2013 (Tampere Image Database 2013) dataset, which contains:
- Reference (clean) images
- Distorted images with various types of noise
- Ground truth for evaluation

## Evaluation Metrics

- **PSNR**: Peak Signal-to-Noise Ratio - measures image quality
- **SSIM**: Structural Similarity Index - measures structural similarity

## Results

The trained models achieve significant noise reduction while preserving image details and structure. Performance varies based on:
- Noise type and intensity
- Image complexity
- Model architecture

## Technical Details

- **Framework**: PyTorch
- **Image Size**: 128x128 (configurable)
- **Batch Size**: 16
- **Learning Rate**: 0.001
- **Epochs**: 20 (configurable)
- **Loss Function**: Mean Squared Error (MSE)

## Contributing

This is a Bachelor's Thesis Project. For questions or suggestions, please contact the author.

## License

This project is for educational purposes as part of a Bachelor's Thesis.

## Author

**Aman** - Bachelor's Thesis Project on Image Denoising using Deep Learning

---

*This project demonstrates the application of deep learning techniques for image denoising, showcasing both theoretical understanding and practical implementation of computer vision algorithms.*
