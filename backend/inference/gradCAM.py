import torch
import numpy as np
import cv2
from PIL import Image

def generate_heatmap(model, image_tensor, sex_tensor, target_layer):
    # Generate a Grad-CAM++ heatmap over the image_tensor
    # Inputs:
    # - model: a preloaded PyTorch model
    # - image_tensor: Input image tensor
    # - sex_tensor: Gender tensor
    # - target_layer: Name of the layer in the model for which Grad-CAM is applied
    # Output:
    # - heatmap: Heatmap overlay as NumPy array

    # Lists to store activations
    activations = []
    gradients = []
    hooks = []

    # Define hooks
    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    # Register hooks at target_layer
    for name, module in model.named_modules():
        if name == target_layer:
            hooks.append(module.register_forward_hook(forward_hook))
            hooks.append(module.register_backward_hook(backward_hook))
            break
    else:
        raise ValueError(f"Layer {target_layer} not found in model")
    
    try:
        # Forward pass (model should already be in eval mode)
        image_tensor.requires_grad_()
        output = model(image_tensor, sex_tensor)
        bone_age = output.squeeze()

        # Backward pass
        model.zero_grad()
        bone_age.backward()

        # Extract activation and gradient
        activation = activations[0] # shape: [B, C, H, W]
        gradient = gradients[0] # shape: [B, C, H, W]

        # Compute weights and heatmap
        # weights = torch.mean(gradient, dim=(2,3), keepdim=True)
        # heatmap = torch.sum(weights * activations[0], dim=1)
        # heatmap = heatmap.squeeze().cpu().detach().numpy()
        # heatmap = np.maximum(heatmap, 0) #mimic ReLU
        # #heatmap /= np.max(heatmap) # if np.max(heatmap) > 0 else 0
        # heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap) + 1e-8)

        # Grad-CAM++ Weights
        grad_squared = gradient ** 2
        grad_third = grad_squared * gradient
        sum_activations = torch.sum(activation, dim=(2,3), keepdim=True)

        alpha_num = grad_squared
        alpha_denom = 2 * grad_squared + grad_third * sum_activations
        alpha_denom = torch.where(alpha_denom != 0.0, alpha_denom, torch.ones_like(alpha_denom)) #avoid div by 0
        
        alphas = alpha_num / alpha_denom
        relu_grad = torch.relu(gradient)
        weights = torch.sum(alphas * relu_grad, dim=(2,3), keepdim=True) # shape: [B, C, 1, 1]

        # Weighted sum of activations
        weighted_activations = weights * activation # shape: [B, C, H, W]
        heatmap = torch.sum(weighted_activations, dim=1) # shape: [B, H, W]

        # Process
        heatmap = heatmap.squeeze().cpu().detach().numpy()
        heatmap = np.maximum(heatmap, 0) #mimic ReLU
        heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap) + 1e-8)

        return heatmap # shape: [H, W]
    finally:
        # Clean up hooks
        for h in hooks:
            h.remove()

def overlay_heatmap(heatmap, image):
    # Overlay Grad-CAM heatmap over the image
    # Inputs:
    # - heatmap: 2D numpy array from generate_heatmap()
    # - image: Image to overlay on (PIL.Image or torch.Tensor)
    # Output:
    # - overlaid: Heatmap overlaid on image

    # Process input image
    if isinstance(image, Image.Image):
        image_np = np.array(image.convert("RGB")) # Convert grayscale to rgb
    elif isinstance(image, torch.Tensor):
        if image.dim() == 4: image = image.squeeze(0) # Remove batch dim
        image_np = image.cpu().detach().numpy()
        image_np = np.transpose(image_np, (1,2,0)) # CHW to HWC
        image_np = (image_np * 255).astype(np.uint8) # Assumes normalised
    else:
        raise TypeError("Unsupported image type. Must be PIL Image or Tensor")
    
    # Resize and convert to colour
    #raise TypeError(f" heatmap: {heatmap.shape}")
    heatmap = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
    heatmap = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Overlay on image
    overlaid = cv2.addWeighted(image_np, 0.6, heatmap, 0.4, 0)

    return overlaid