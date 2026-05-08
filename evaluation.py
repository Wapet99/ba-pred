import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from backend.training.preprocessing import preprocess_image
from backend.training.models import EffB4Model

TRAINMEAN = 127.32
TRAINSTD = 41.18

# Set seed for reproducibility
torch.manual_seed(42)
torch.cuda.empty_cache()

# Prepare directory links for file locations
current_dir = os.path.dirname(os.path.abspath(__file__)) #gets current directory
data_dir = os.path.join(current_dir, "backend", "training", "data") #backend/training/data
test_data_path = os.path.join(data_dir, "test.csv")
weight_path = os.path.join(current_dir, "backend", "model", "EffB4_25p_25.pth")

# Load structured data
def load_data(data_path):
    data = []
    with open(data_path, "r") as f:
        lines = f.readlines()[1:] #ignore headers

    for line in lines: 
        id_, boneage, male = line.strip().split(',')
        filename = f"{id_}.png"
        image_path = os.path.join(data_dir, "boneage-test-dataset", filename)
        data.append((image_path, float(boneage), male))
    return data

test_data = load_data(test_data_path)

# Prepare Dataset class
class BoneAgeDataset(Dataset):
    def __init__(self, data, transform=None, tmean=0, std=1):
        self.data = data
        self.transform = transform
        self.tmean = tmean
        self.std = std

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        im_path, boneage, is_male = self.data[idx]
        image = Image.open(im_path).convert("L")

        if self.transform:
            image = self.transform(image)

        image = image.repeat(3,1,1)
        gender_tensor = torch.tensor([1.0 if is_male else 0.0])
        boneage_tensor = torch.tensor([(boneage-self.tmean)/self.std], dtype=torch.float32)

        return image, boneage_tensor, gender_tensor, im_path

# Transforms
height=width=512
img_transform = preprocess_image

# Make dataset and loader
test_dataset = BoneAgeDataset(test_data, transform=img_transform, tmean=TRAINMEAN, std=TRAINSTD)
num_workers, batch_size = 0, 4
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Use CUDA if available, else use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# Set up model
model = EffB4Model().to(device)
state_dict = torch.load(weight_path, map_location=device)
model.load_state_dict(state_dict, strict=False)
model.eval()

# Evaluation
total_mae = 0.0
predictions = []

with torch.no_grad():
    for inputs, boneages, genders, paths in test_loader:
        inputs = inputs.to(device)
        boneages = boneages.to(device)
        genders = genders.to(device)

        outputs = model(inputs, genders)

        # Denormalise
        outputs_denorm = outputs * TRAINSTD + TRAINMEAN
        boneages_denorm = boneages * TRAINSTD + TRAINMEAN

        mae_batch = torch.abs(outputs_denorm - boneages_denorm).mean().item() #average error per batch
        total_mae += mae_batch * inputs.size(0)

        # Store results
        for img_path, pred, gt in zip(paths, outputs_denorm.cpu().numpy(), boneages_denorm.cpu().numpy()):
            predictions.append((os.path.basename(img_path), float(pred[0]), float(gt[0])))

final_mae = total_mae / len(test_loader.dataset)
print(f"Test MAE: {final_mae:.3f} months")

# Save predictions to csv
output_csv = os.path.join(current_dir, "evaluation_results.csv")
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "predicted_boneage", "actual_boneage"])
    writer.writerows(predictions)

print(f"Saved detailed results to {output_csv}")

