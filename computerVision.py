### Here we apply basic implementation of computer vision!

### Basic pipelines:
##### torchvision - pytorch vision (tv) based domain library
##### tv.datasets - datasets and dataloasing
##### tv.models - pretrained computer vision models to leveraged
##### tv.transforms - functions to manipulate vision data for application with model
##### torch.utils.data.datasets - bases dataset class for pytorch
##### torch.utils.data.dataloader - create python iterable over a datasets
### the last two mostly for making your own custom datasets

import torch
from torch import nn
import torchvision
from torchvision import datasets
from torchvision import transforms
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
import numpy as numpy

print(torch.__version__)
print(torchvision.__version__)

# start with the mnist database to recornize cloths
transform = torchvision.transforms.ToTensor()
train_data = datasets.FashionMNIST(
    root = "data", 
    train = True,
    download = True, 
    transform=transform, #how would love to transform the data
    target_transform= None # how do you want to transform
)

test_data = datasets.FashionMNIST(
    root = "data",
    train = False,
    download=True,
    transform=transform,
    target_transform=None
)

# pytorch defaults to c*h*w
image, label = train_data[0]
class_names = train_data.classes
class_to_idx = train_data.class_to_idx
train_data.targets
image.shape
len(image)


## visualize data
plt.imshow(image.squeeze(), cmap = "gray")
plt.title(class_names[label])
plt.axis(False)
plt.show()
## plot many images
torch.manual_seed(42)
fig = plt.figure(figsize=(9, 9))
rows, cols = 4, 4
for i in range(1, rows*cols+1):
    random_idx = torch.randint(0, len(train_data), size = [1]).item()
    img, label = train_data[random_idx]
    fig.add_subplot(rows, cols, i)
    plt.imshow(img.squeeze(), cmap = "gray")
    plt.title(class_names[label])
    plt.axis(False)
plt.show()

# batches is important because it is important not to store your data all in one hit in the memory
# more gradients can be updated per epoch. instead of one as we've seen before, 32 can be updated at the same time
### overall it is computationally effiecient

from torch.utils.data import DataLoader
batch = 32
train_dataloader = DataLoader(train_data,
                              batch,
                              shuffle = True)

test_dataloader = DataLoader(test_data,
                             batch,
                             shuffle = True)

## see what's inside the train_dataloader
torch.manual_seed(42)
train_features_batch, train_labels_batch = next(iter(train_dataloader))
train_features_batch.shape

random_idx = torch.randint(0, len(train_features_batch), size = [1]).item()
img, label = train_features_batch[random_idx], train_labels_batch[random_idx]
img.shape
plt.imshow(img.squeeze(), cmap = "gray")
plt.title(class_names[label])
plt.axis(False)
plt.show()  ## here we see single image without bash dimensions

### always start with a baseline model when building machine learning model
###  baseline is a simple model that can be improve subsequent experiments

flatten_model = nn.Flatten()
x = train_features_batch[0]
output = flatten_model(x) # Forward pass
output.shape # flattens the height and width to one dimension

# so let's build a baseline wiht a linear model. reason why we flatten to make..
# ..it easy for the linear model

class fashionModel(nn.Module):
    def __init__(self, input_shape : int, 
                 hidden_units : int,
                 output_shape : int):
        super().__init__()
        self.stack_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_shape)
        )
    def forward(self, x):
        return self.stack_layer(x)

# Instantiate the model
model = fashionModel(input_shape=28*28,
                     hidden_units=10,
                     output_shape=len(class_names) 
                     )
_ = model # Model achitechture is not printed

# test the model
model_test = torch.rand([1, 1, 28, 28])
model(model_test) # OK WE have 10 logits or outputs for each of the 10 classes or labels
model.state_dict()
 
## Multiclass classificsation so crossentropy loss function
## can get helper functions for ease use. 
# so let's check if it's downloaded or not and download it. from githup, don't forget to get the rawlink
# link from pytorch deep learning helper function

import requests
from pathlib import Path

#download helper function
if Path("helper_finctions.ph").is_file():
    print("helper_functions.py is already downloaded, skipping download...")
else:
    print("Downloading helper_functions.py")
    requests = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/refs/heads/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(requests.content)

from helper_functions import accuracy_fn

### set up now the lost function and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model.parameters(), lr = 0.1)

# make a function to time our experiments
from timeit import default_timer as timer
def print_train_time(start: float,
                     end: float):
    """prints difference btw start and end run time"""
    total_time = end - start
    print(f"train time on : {total_time:.3f} seconds")
    return total_time

start_time = timer()
end_time = timer()
print_train_time(start_time, end_time) ## all good
 

# Get training progress bars
from tqdm.auto import tqdm
# set the seed and strt the time
torch.manual_seed(42)
start_timer = timer()
epochs = 3
#model.train()
for epoch in tqdm(range(epochs)):
    print(f"epoch : {epoch}\n-----")
    
    # trianing
    train_loss = 0
    # add a loop to loop throubh the training batches
    for batch, (x, y) in enumerate(train_dataloader):
        _ = model.train()
        # forward pass
        pred = model(x)

        # calculate loss per batch
        loss = loss_fn(pred, y)
        train_loss += loss # accumulate train loss

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()
        
        if batch % 400 == 0:
            print(f"looked at {batch *  len(x)}/{len(train_dataloader.dataset)} samples.")
    # devide total train loss by len of traindataloader
    train_loss /= len(train_dataloader)

    ### Testing the model while training
    test_loss, test_acc = 0, 0
    _ = model.eval()
    with torch.inference_mode():
        for x_test, y_test in test_dataloader:
            # forward pass
            test_pred = model(x_test)
            test_loss += loss_fn(test_pred, y_test)
            test_acc += accuracy_fn(y_test, test_pred.argmax(dim=1))
        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)

    print(f"\nTrain_loss : {train_loss:.4f} | test loss : {test_loss:.4f}, test acc : {test_acc:.4f}%")

    #print(f"\nTrain_loss : {train_loss:.4f}")

    # get timer
    end_timer = timer()
    total_trian_time = print_train_time(start_timer, 
                                        end_timer)

# Make predictions and get model results
torch.manual_seed(42)
def eval_mode(model : torch.nn.Module,
              data_loader : torch.utils.data.DataLoader,
              loss_fn : torch.nn.Module,
              accuracy_fn):
    """Returns a dictionary containing the results of model predict data_loader"""
    loss, acc = 0, 0
    model.eval()
    with torch.inference_mode():
        for x, y in tqdm(data_loader):
            pred = model(x)

            # accumulate the loss fn
            loss += loss_fn(pred, y)
            acc += accuracy_fn(y, pred.argmax(dim=1))
        loss /= len(data_loader)
        acc /= len(data_loader)
    return {"model_name" : model.__class__, # only works when model was created with a class
            "model_loss" : loss.item(),
            "model_acc" : acc}

model_results = eval_mode(model,
                          test_dataloader,
                          loss_fn,
                          accuracy_fn)
for key, value in model_results.items():
    print(f"{key}: {value}")

# print("CUDA available:", torch.cuda.is_available())
# print("MPS available:", torch.backends.mps.is_available())

## Let's start using the GPU
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


################
# Let's optimize the model by including non linearity and run it on gpu
 
class fashionModel_2(nn.Module):
    def __init__(self, input_shape : int, 
                 hidden_units : int,
                 output_shape : int):
        super().__init__()
        self.stack_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
            nn.ReLU()
        )
    def forward(self, x):
        return self.stack_layer(x)
    
# Create an isntance of the model
torch.manual_seed(42)
model = fashionModel_2(input_shape=784, # output of 28*28
                       hidden_units=10,
                       output_shape=len(class_names)).to(device)
next(model.parameters()).device
model

loss_func = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

### Training function

torch.manual_seed(42)
epochs = 3
#model.train()
def training_loop(model, epochs, loss_func, accuracy_fn, optimizer, train_dataloader, test_dataloader):
    start_timer = timer()
    for epoch in tqdm(range(epochs)):
        print(f"epoch : {epoch}\n-----")
        
        # trianing
        train_loss, acc = 0, 0
        # add a loop to loop throubh the training batches
        for batch, (x, y) in enumerate(train_dataloader):
            x, y = x.to(device), y.to(device)
            _ = model.train()
            # forward pass
            pred = model(x)

            # calculate loss per batch
            loss = loss_func(pred, y)
            train_loss += loss # accumulate train loss
            acc += accuracy_fn(y, pred.argmax(dim=1))

            optimizer.zero_grad()
            loss.backward()

            optimizer.step()
            
            if batch % 400 == 0:
                print(f"looked at {batch *  len(x)}/{len(train_dataloader.dataset)} samples.")
        # devide total train loss by len of traindataloader
        train_loss /= len(train_dataloader)
        acc /= len(train_dataloader)

        ### Testing the model while training
        test_loss, test_acc = 0, 0
        _ = model.eval()
        with torch.inference_mode():
            for x_test, y_test in test_dataloader:
                x_test, y_test = x_test.to(device), y_test.to(device)
                # forward pass
                test_pred = model(x_test)
                test_loss += loss_fn(test_pred, y_test)
                test_acc += accuracy_fn(y_test, test_pred.argmax(dim=1))
            test_loss /= len(test_dataloader)
            test_acc /= len(test_dataloader)

        print(f"\nTrain_loss : {train_loss:.4f} | test loss : {test_loss:.4f} | train acc : {acc:.2f}%, test acc : {test_acc:.2f}%")

        #print(f"\nTrain_loss : {train_loss:.4f}")

        # get timer
        end_timer = timer()
        print_train_time(start_timer, end_timer)
        
#$ Run the training loop
training_loop(model, epochs, loss_func, accuracy_fn, optimizer, train_dataloader, test_dataloader)

