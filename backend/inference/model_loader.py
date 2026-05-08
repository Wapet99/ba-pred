import torch
from training.models import BoneAgeModel, EffB4Model


def load_model(target, model_path: str, device: str = "cpu") -> torch.nn.Module:
    """
    Load the BoneAgeModel from the specified checkpoint file.
    
    Args:
        model_path (str): Path to the .pth model file.
        device (str): 'cpu' or 'cuda'.
    
    Returns:
        model (torch.nn.Module): Loaded model ready for inference.
    """
    checkpoint = torch.load(model_path, map_location=device)

    match target:
        case "test":
            model = BoneAgeModel(
                backbone=checkpoint.get("backbone", "mobilenetv2"),
                pretrained=True,
                use_sex=checkpoint.get("use_sex", True),
                sex_embedding_dim=checkpoint.get("sex_embedding_dim", 16),
                mean=checkpoint.get("mean", 0.0),
                std=checkpoint.get("std", 1.0)
            )
        case "default":
            model = EffB4Model()
            
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model