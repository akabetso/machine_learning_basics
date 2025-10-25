### Here, we recreate a model to improve the PIMA Indian diabetes dataset. 
### Following the last base model (linear + non linear), the model achieved a 75% accuracy on test dataset. 
### Based on this we will see if we get a better results. Let's go.

import kagglehub
import os
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import torch
from torch import nn
import numpy as np
from sklearn.model_selection import train_test_split

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else: device = torch.device("cpu")

# Let's start by importing the dataset.
path = kagglehub.dataset_download("uciml/pima-indians-diabetes-database")
os.listdir(path) 
# get the full path and pass it to a dataframe or vector
diabetes_path = os.path.join(path, "diabetes.csv")
data_df = pd.read_csv(diabetes_path)

## Here we have a dataframe where the last column is label names Outcome!
y = data_df["Outcome"]
len(y) # 788 Patients

x = data_df.drop("Outcome", axis = 1).values # axis = 1 takes the column, and .values transforms the df to array
x.shape # (788, 8),  each sample lives in 8 dimension. 
### This sample is too small to load in batches, but will try and see since cnn uses dataloaders.

# Convert to tensors before converting to dataset and dataloader
x, y = np.array(x), np.array(y) # Make data np array to use the below statement to convert to tensor
x, y = torch.from_numpy(x).type(torch.float), torch.from_numpy(y).type(torch.float)

# split data into train and test before implementing dataset and dataloader
x_train, x_test, y_train, y_test = train_test_split(x,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)
x_train.shape, x_test.shape, y_train.shape, y_test.shape
train_dataset = TensorDataset(x_train, y_train)
test_dataset = TensorDataset(x_test, y_test)

train_dataloader = DataLoader(train_dataset, batch_size = 2, shuffle = True)
test_dataloader = DataLoader(test_dataset, batch_size=2, shuffle = True)

# Dataloaders all set for itterables. so let's proceed.

# Define the model
class pima_cnn_model(nn.Module):
    """
    This Model tries to implement, cnn to the pima diabetes dataset.
    The model achieved 75% accuracy on the based linear/nonlinear model.
    The trick is to try to fit this model to cnn to learn patterns then fit output ot the base model for classification
    We will then estimate the output to see the if the results are better or not!
    """
    def __init__(self, input_shape : int, hidden_units : int, output_shape : int):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv1d(in_channels = input_shape,
                      out_channels = hidden_units,
                      kernel_size = 3,
                      stride = 1,
                      padding = 1),
            nn.ReLU(),
            nn.Conv1d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=1)            
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv1d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*8, 
                      out_features=output_shape)
        )
    
    # forward pass
    def forward(self, x):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        #print(x.shape)
        x = self.classifier(x)
        return x

# Now that we have build the model, let's instantiate it
input_shape = 1
hidden_units = 10
output_shape = 1
model = pima_cnn_model(input_shape, hidden_units, output_shape)
model.to(device)

# Define loss function and optimizer
loss_func = nn.BCEWithLogitsLoss() # Binary classification
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

# run a training loop for the model
from tqdm import tqdm
from helper_functions import accuracy_fn
from timeit import default_timer as timer

epochs = 5
model.train()
for epoch in tqdm(range(epochs)):
    start_time = timer()
    print(f"epoch : {epoch}\n------------")
    train_loss, train_acc = 0, 0

    for batch, (x, y) in enumerate(train_dataloader):
        y = y.to(device)
        x = x.unsqueeze(1).to(device) # [batch, 1, 8]

        logits = model(x).squeeze()
        preds = torch.round(torch.sigmoid(logits))

        loss = loss_func(logits, y)
        train_loss += loss

        acc = accuracy_fn(y, preds)
        train_acc += acc

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            print(f"locked at {batch * len(x)}/{len(train_dataloader.dataset)}")
    train_loss /= len(train_dataloader)
    train_acc /= len(train_dataloader)
    end_time = timer()
    total_time = end_time - start_time
    print(f"epoch : {epoch} | loss : {train_loss:.4f} | acc : {train_acc:.2f}% | runtime : {total_time}")

### all the giminatics I have tried here does not work model refuses to train above 66% accuracy
# Let's just try this on the testing data.

model.eval()
test_loss, test_acc = 0, 0
with torch.inference_mode():
    for x, y in tqdm(test_dataloader, desc = "Making predictions..."):
        y = y.to(device)
        x = x.unsqueeze(1).to(device)

        # forward pass
        logits = model(x).squeeze()
        preds = torch.round(torch.sigmoid(logits))

        loss = loss_func(logits, y)
        test_loss += loss

        acc = accuracy_fn(y, preds)
        test_acc += acc
    test_loss /= len(test_dataloader)
    test_acc /= len(test_dataloader)
    print(f"loss : {test_loss:.4} | accuracy : {test_acc:.2f}%")

# Test accuracy stays below 65%, There should be another method to make it better. 

