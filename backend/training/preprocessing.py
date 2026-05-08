import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import random

def preprocess_image(image: Image.Image, augment: bool = False):
    # Takes an input grayscale image, applies CLAHE, resizes it to 512x512, converts it to tensor, and normalises
    # Inputs:
    # - image (PIL.Image): Grayscale ('L') image loaded using PIL
    # - augment (bool): If True, apply augmentations
    # Outputs:
    # - torch.Tensor: Preprocessed image tensor

    # Augmentation based on Deeplasia paper, missing Gamma Correction and Sharpening
    augmentation = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees = 30,
            translate = (0.3, 0.3),
            scale = (0.7, 1.3),
            shear = 10
        ),
        transforms.Lambda(lambda img: img.point(lambda p: p * 1.2))  # crude brightness boost
    ])

    # Apply CLAHE to enhance contrast
    image = apply_clahe(image)

    # To process image
    preprocess = transforms.Compose([
        transforms.Resize((512,512)),
        transforms.ToTensor(), # Shape [1, H, W]
        transforms.Normalize(mean = [0.5], std = [0.5])
    ])

    if augment:
        image = augmentation(image)

    return preprocess(image)


def apply_clahe(image: Image.Image):
    # Applies CLAHE to a PIL grayscale Image, returning a grayscale Image
    image_np = np.array(image)
    if len(image_np.shape) != 2:
        raise ValueError("Image must be grayscale")
    clahe = cv2.createCLAHE(clipLimit = 3.0, tileGridSize = (8, 8))
    enhanced = clahe.apply(image_np)
    return Image.fromarray(enhanced)