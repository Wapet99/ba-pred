import os
import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt
from preprocessing import preprocess_image #assumes preprocessing.py in same folder

TRAINMEAN = 127.32
TRAINSTD = 41.18

# Set seed for reproducibility
torch.manual_seed(42)
torch.cuda.empty_cache()

# Prepare directory links for file locations
current_dir = os.path.dirname(os.path.abspath(__file__)) #gets current directory
#parent_dir = os.path.dirname(current_dir) #needed if current directory does not contain data folder
#data_dir = os.path.join(parent_dir, "data")
data_dir = os.path.join(current_dir, "data") #current directory contains data files
#print(f"curent: {current_dir}\n parent: {parent_dir}\n data: {data_dir}\n")

# Get data paths
test_data_path = os.path.join(data_dir, "test.csv")
train_data_path = os.path.join(data_dir, "train.csv")
val_data_path = os.path.join(data_dir, "validation.csv")

# Load structured data
def load_data(data_path, split_type):
    data = []
    with open(data_path, "r") as f:
        lines = f.readlines()[1:] #ignore headers

    for line in lines: 
        id_, boneage, male = line.strip().split(',')
        filename = f"{id_}.png"
        if split_type == "train":
            image_path = os.path.join(data_dir, "boneage-training-dataset", filename)
        elif split_type == "test":
            image_path = os.path.join(data_dir, "boneage-test-dataset", filename)
        elif split_type == "val":
            sub1 = os.path.join(data_dir, "boneage-validation-dataset", "boneage-validation-dataset-1", filename)
            sub2 = os.path.join(data_dir, "boneage-validation-dataset", "boneage-validation-dataset-2", filename)
            image_path = sub1 if os.path.exists(sub1) else sub2
        data.append((image_path, float(boneage), male))
    return data

train_data = load_data(train_data_path, "train")
val_data = load_data(val_data_path, "val")
test_data = load_data(test_data_path, "test")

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

        return image, boneage_tensor, gender_tensor

# Transforms
height=width=512
#img_transform=tf.Compose([tf.Resize((height,width)), tf.ToTensor(),tf.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
#img_transform=tf.Compose([tf.Resize((height,width)), tf.ToTensor()])
img_transform = preprocess_image

# Make datasets and loaders
train_dataset = BoneAgeDataset(train_data, transform=img_transform, tmean=TRAINMEAN, std=TRAINSTD)
val_dataset = BoneAgeDataset(val_data, transform=img_transform, tmean=TRAINMEAN, std=TRAINSTD)
test_dataset = BoneAgeDataset(test_data, transform=img_transform, tmean=TRAINMEAN, std=TRAINSTD)
#print(train_dataset.__getitem__(1))

#num_workers = min(4, os.cpu_count() // 2)
num_workers, batch_size = 0, 4
#print(f"Num workers: {num_workers}")
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Use CUDA if available, else use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# If using pretrained weights
weight_path = "EffB4_p_25.pth"
state_dict = torch.load(weight_path, map_location=device)
state_dict_f = {k: v for k, v in state_dict.items() if not k.startswith("fc_combined")} #purge the old unormalised output layer

# -------------------------------------------------------------------------------------------------------------
## Model Building
class EffB4Model(nn.Module):
    def __init__(self):
        super(EffB4Model, self).__init__()

        self.base = models.efficientnet_b4(weights=None)

        # Modify first layer to take grayscale
        # self.base.features[0][0] == nn.Conv2d(
        #     in_channels=1, #from 3 to 1
        #     out_channels=self.base.features[0][0].out_channels,
        #     kernel_size=self.base.features[0][0].kernel_size,
        #     stride=self.base.features[0][0].stride,
        #     padding=self.base.features[0][0].padding,
        #     bias=False
        # )

        self.base.classifier = nn.Identity() #remove final classifier
        num_features = self.base.classifier.in_features if hasattr(self.base.classifier, 'in_features') else 1792 #from above line, will default to 1792

        # Fully connected layer with 32 neurons for gender
        self.gender_fc = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU()
        )
        # Fully connected layer
        self.fc_combined = nn.Sequential(
            nn.Linear(num_features + 32, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)  # Output: bone age (1 neuron)
        )

    def forward(self, image, gender):
        # image: [B, 1, H, W] (1 channel for grayscale)
        features = self.base.features(image) # shape: [B, C, H, W]
        pooled = features.mean(dim=[2,3]) # shape: [B, C]

        gender = gender.view(-1,1).float()
        gender_repr = self.gender_fc(gender)

        combined = torch.cat((pooled, gender_repr), dim=1)
        output = self.fc_combined(combined)
        return output

# Define models
model1 = EffB4Model()
#model1.load_state_dict(state_dict_f, strict=False)
#model2 = 
#model3 = models.segmentation.deeplabv3_resnet50(pretrained=True) # Standard with weights
#model3.classifier[4] = nn.Conv2d(256, 19, kernel_size=(1,1), stride=(1, 1))
models = [model1]
names = ["EffB4"]
prefix = ["EffB4_n"]
num_epochs = 50

mae_train_histories = []
mae_val_histories = []

for ind in range(len(models)):
    ## Train
    model = models[ind]
    print(f"Training model: {names[ind]}\n")
    # Define the loss function and optimiser
    criterion = nn.HuberLoss(delta=(4.2/TRAINSTD)) #nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(delta=4.2) This is MSE, MAE, or Combination of both, delta is set to 4.2 months
    optimiser = optim.Adam(model.parameters(), lr=0.001)

    # Move model to device
    model = model.to(device)

    # Training and Validation histories
    train_mae_history = []
    val_mae_history = []

    # Train the model
    for epoch in range(num_epochs):
        print(f"Epoch: {epoch+1}/{num_epochs}")
        # Train the model on the training set
        model.train()
        train_loss = 0.0
        for inputs, boneages, genders in train_loader:
            # Move the data to the device
            inputs = inputs.to(device)
            boneages = boneages.to(device)
            genders = genders.to(device)

            # Zero the parameter gradients
            optimiser.zero_grad()

            # Forward + backward + optimize
            outputs = model(inputs, genders)
            loss = criterion(outputs, boneages)
            loss.backward()
            optimiser.step()

            # Update the training loss
            #train_loss += loss.item() * inputs.size(0)
            outputs_denorm = outputs * TRAINSTD + TRAINMEAN
            boneages_denorm = boneages * TRAINSTD + TRAINMEAN
            mae = torch.abs(outputs_denorm - boneages_denorm).mean().item() #average error per batch
            train_loss += mae * inputs.size(0) #average error per batch * batch size

        # Save training mae
        train_mae = train_loss / len(train_loader.dataset)
        train_mae_history.append(train_mae)

        # Save every 25 and evaluate model every 3 iterations
        if (epoch+1) % 3 == 0 or (epoch+1) == num_epochs:
            if (epoch+1) % 25 == 0:
                # Save the model
                path = prefix[ind]+str(epoch+1)+".pth"
                print(f"Saving model as {path}")
                torch.save(model.state_dict(), path)

            # Evaluate the model on the test set
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, boneages, genders in val_loader:
                    # Move the data to the device
                    inputs = inputs.to(device)
                    boneages = boneages.to(device)
                    genders = genders.to(device)

                    # Forward
                    outputs = model(inputs, genders)
                    loss = criterion(outputs, boneages)
                    #val_loss += loss.item() * inputs.size(0)
                    outputs_denorm = outputs * TRAINSTD + TRAINMEAN
                    boneages_denorm = boneages * TRAINSTD + TRAINMEAN
                    mae = torch.abs(outputs_denorm - boneages_denorm).mean().item() #average error per batch
                    val_loss += mae * inputs.size(0) #average error per batch * batch size

            val_mae = val_loss / len(val_loader.dataset)
            val_mae_history.append((epoch+1, val_mae))

            # Print the training and test loss and accuracy
            print(f"Epoch [{epoch + 1}/{num_epochs}] Train MAE: {train_mae:.3f} Val MAE: {val_mae:.4f}")

    mae_train_histories.append((names[ind], train_mae_history))
    mae_val_histories.append((names[ind], val_mae_history))

## Plotting
fig, axes = plt.subplots(1, len(mae_train_histories), figsize=(6 * len(mae_train_histories), 5), sharey=True)
if len(mae_train_histories) == 1:
    axes = [axes] #Ensures iterability even if there is only 1 history

for idx, name in enumerate([x[0] for x in mae_train_histories]):
    ax = axes[idx]
    
    # Plot train MAE
    train_mae = mae_train_histories[idx][1]
    ax.plot(range(1, len(train_mae)+1), train_mae, label="Train MAE", color="blue")

    # Plot val MAE only at validated epochs
    val_mae_data = mae_val_histories[idx][1]
    if val_mae_data:
        val_epochs, val_mae = zip(*val_mae_data)
        ax.plot(val_epochs, val_mae, label="Val MAE", color="orange", marker='o')

    ax.set_title(f"{name} MAE per Epoch")
    ax.set_xlabel("Epoch")
    if idx == 0:
        ax.set_ylabel("Mean Absolute Error")
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.show()