### Build the first convolutional neural network, similar to previous based model but uses a different layer (CNN)
import torch
from torch import nn
# Create a cnn
class fashionMNISTmodel_cnn(nn.Module):
    """
    Model archictecture that replicates the TinyVGG
    model from CNN explainer website
    go to pytorch conv2d to see the documentation and hyperparameters
    """
    def __init__(self, input_shape : int, hidden_units: int, output_shape: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, # conv2d for 2d dataset
                      out_channels=hidden_units,
                      kernel_size=3, # hyperparam
                      stride=1, # hyperparam
                      padding=1), # values we can set ourselves or hyperparameters.
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding = 1),
            nn.ReLU(),
            # maxpool takes the max of a kernel window
            nn.MaxPool2d(kernel_size=2) # applies 2d max pooling over an input signal composed of many input planes
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride = 1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride = 1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*7*7, # there's a trick to calculating this.
                      out_features=output_shape)
        )
    # forward pass
    def forward(self, x):
        x = self.conv_block(x)
        #print(x.shape)
        x = self.conv_block_2(x)
        #print(x.shape)
        x = self.classifier(x)
        #print(x.shape)
        return x

### Stepping through nn.conv2d 

# Create a batch of images
torch.manual_seed(42)
images = torch.randn(size = (32, 3, 64, 64))
images.shape
images.ndim

## See the data
import matplotlib.pyplot as plt
img = images[0]
img = img.permute(1, 2, 0)
plt.imshow(img)
plt.show()
print(f" image shape is {images.shape}")
print(f"single image compositin: {images[0]}")

# Try the conv2d layer and see output
torch.manual_seed(42)
conv_layer = nn.Conv2d(in_channels=3,
                       out_channels=10,
                       kernel_size=(3, 3),
                       stride=1,
                       padding=1)
test_image = images[0]
conv_output = conv_layer(test_image)
test_image.shape
conv_output.shape
# See the output with maxpool2d
max_pool_layer = nn.MaxPool2d(kernel_size=2)
# pass data through the conv layer
test_image_through_conv = conv_layer(test_image)
test_image_through_conv.shape
test_image_through_conv_and_max_pool = max_pool_layer(test_image_through_conv)
test_image_through_conv_and_max_pool.shape

## Get the fashionmnist image data
import torchvision
from torchvision import datasets
# Get the class names
class_names = datasets.FashionMNIST.classes
class_names # 10 different classes       
   
# Setup the dataset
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
plt.imshow(image.squeeze(), cmap="gray")
plt.show()

# train and test the model
torch.manual_seed(42)
torch.mps.manual_seed(42)

from timeit import default_timer as timer
from tqdm import tqdm
from helper_functions import accuracy_fn
from torchvision import transforms
from torch.utils.data import DataLoader

# Setup device agnostic code
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else: device = torch.device("cpu")
print(f"Using device: {device}")

train_dataloader = torch.utils.data.DataLoader(train_data, batch_size = 32, shuffle = True)
test_dataloader = torch.utils.data.DataLoader(test_data, batch_size = 32, shuffle = False)

# Istantiate model
torch.manual_seed(42) 
model = fashionMNISTmodel_cnn(input_shape=1, # gray scale image one color channel 
                              hidden_units=10,
                              output_shape=len(class_names)).to(device)

# setup loss and optimizer
loss_func = nn.CrossEntropyLoss() # multiclassification
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

# Make timer for training and testing
def train_test_time(start: float, end: float) -> str: # -> tells the function to return a string.
    """This functions takes a time start and end time and returns the run time difference"""
    run_time = end - start
    return f"{run_time:.2f} seconds"

# Train the model
epochs = 3
for epoch in tqdm(range(epochs)):
    start_time = timer()
    print(f"epoch: {epoch}\n-----------")
    
    # training
    train_loss, train_acc = 0, 0
    # data will be fed into dataloaders to be itterable
    for batch, (x, y) in enumerate(train_dataloader):
        x, y = x.to(device), y.to(device)
        # forward pass
        _ = model.train()
        logits = model(x)
        pred = logits

        # loss and acc
        loss = loss_func(pred, y)
        train_loss += loss

        y_pred = pred.squeeze()

        acc = accuracy_fn(y_true = y, y_pred = pred.argmax(dim=1))
        train_acc += acc

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 400 == 0:
            tqdm.write(f"Locked at {batch * len(x)}/{len(train_dataloader.dataset)} samples")
        
    # print average loss and accuracy per batch
    train_loss /= len(train_dataloader)
    train_acc /= len(train_dataloader)
    end_time = timer()
    run_time = train_test_time(start_time, end_time)
    tqdm.write(f"epoch : {epoch} | loss : {train_loss:.4f} | accuracy : {train_acc:.2f}% | runtime : {run_time}")

# Test the model
test_loss, test_acc = 0, 0
model.eval() # turn on eval mode
with torch.inference_mode(): # turn off gradient for testing
    start_time = timer()
    for x, y in test_dataloader:
        x, y = x.to(device), y.to(device)
        
        logits = model(x)
        test_loss += loss_func(logits, y).item() # .item() extracts the float value from the scalar tensor...
        # ...so test_loss stays a float the whole time (tensor is not moved around in each batch). It's faster, efficient & simple
        test_acc += accuracy_fn(y, logits.argmax(dim = 1))
        # gradients are deactivated on evaluation mode
    test_loss /= len(test_dataloader)
    test_acc /= len(test_dataloader)
    end_time = timer()
    run_time = train_test_time(start_time, end_time)
    print(f"test loss : {test_loss:.4f} | test accuracy : {test_acc:2f}% | runtime = {run_time}")

## Model works 90% on the test dataset, amazing!!!
# We achieved 75% with the baseline model, with whis new lighweigth model, we shifted to 90%. Wondefull!!!!css
## For this dataset, we built three model. the first was a basic linear model and we have 88% acc, then we added non...
## ...linearity (non linear activation) and model recuced to 75% acc. and now using this model with a cnn layer blocks inproved to 90% acc.


# Make and evaluate random predictions 
def make_predictions(model : torch.nn.Module,
                     data : list, 
                     device : torch.device = device):
    pred_probs = []
    model.to(device)
    model.eval()
    with torch.inference_mode():
        for sample in data:
            # prepare the sample
            sample = torch.unsqueeze(sample, dim=0).to(device)

            # forward pass
            logits = model(sample)

            pred = torch.softmax(logits.squeeze(), dim = 0)
            pred_probs.append(pred.cpu())
    return torch.stack(pred_probs) # concatenate everything in the list into a single tensor

# randomly select elements from the test dataset
import random
random.seed(42)
test_samples = []
test_labels = []
img, label = test_data[0][:10]
img.shape, label
for sample, label in random.sample(list(test_data), k=19):
    test_samples.append(sample)
    test_labels.append(label)
len(test_samples)

# view the first sample shape
test_samples[0]
plt.imshow(test_samples[0].squeeze(), cmap = "gray")
plt.title(class_names[test_labels[0]])
plt.show()

# make predictions
pred_probs = make_predictions(model, test_samples)
pred_probs[:0]
pred_probs.shape # predictions of k samples each with 10 labelsl
pred_classes = pred_probs.argmax(dim=1)
pred_classes
test_labels

## plot the predictiosn with images
plt.figure(figsize=(9,9))
nrows = 5
ncols = 4
for i, sample in enumerate(test_samples):
    plt.subplot(nrows, ncols, i+1)
    plt.imshow(sample.squeeze(), cmap = "gray") # plot the target image
    pred_label = class_names[pred_classes[i]] # find the prediction
    truth_label = class_names[test_labels[i]] # truth label
    title_text = f"pred : {pred_label} | truth : {truth_label}"
    # check for quality 
    if pred_label == truth_label:
        plt.title(title_text, fontsize = 8, c = "g") # green text if prediction is true
    else: plt.title(title_text, fontsize = 8, c = "r")
    plt.axis(False)
plt.show()


### Confusin matrix
### Confusion matrix are effeicient to evaluating classification models visually
# We can leverage torchmetrics to avoid reinventing the rules
# plot the confusion matrix using mlxtend   
### You can also see machine lr with pytorch and scikit-learn by sebastien raschka
import mlxtend

# Make predictions
preds = []
model.eval()
with torch.inference_mode():
    for x, y in tqdm(test_dataloader, desc = "Making predictions..."):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = torch.softmax(logits.squeeze(), dim = 0).argmax(dim=1)
        preds.append(pred.cpu())

    # concatenate list of predictions into a tensor
    pred_tensor = torch.cat(preds)
    pred_tensor[:10]

# The above is going through each batches. testdatalodaer exist in batches of 32 for this case.
# so here we have 313 batches of 32 samples each or per batch.
# So if we have one prediction per sample, then we should have 10000 predictions
len(pred_tensor) # all goood!!!

# import torch metrics
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix

# Setup confusion intance and compare predictions
confmat = ConfusionMatrix(task = "multiclass", num_classes=len(class_names))
confmat_tensor = confmat(preds = pred_tensor,
                         target = test_data.targets)
fig, ax = plot_confusion_matrix(conf_mat = confmat_tensor.numpy(),
                                class_names=class_names,
                                figsize=(10, 7))
plt.show()

# Save the model
from pathlib import Path
model_path = Path("models")
model_path.mkdir(parents=True, exist_ok=True)
model_name = "pytorch_computer_vision.pth"
model_save_path = model_path / model_name
torch.save(obj=model.state_dict(), f = model_save_path)
#model_state_dict are models learn parameters

# How to load the model
torch.manual_seed(42)
load_model = fashionMNISTmodel_cnn(input_shape=1,
                                   hidden_units=10,
                                   output_shape=len(class_names))
# now load the save param
load_model.load_state_dict(torch.load(f=model_save_path))
load_model.to(device)

# Evaluate the loaded model.
test_loss, test_acc = 0, 0
load_model.eval() # turn on eval mode
with torch.inference_mode(): # turn off gradient for testing
    start_time = timer()
    for x, y in test_dataloader:
        x, y = x.to(device), y.to(device)
        
        logits = load_model(x)
        test_loss += loss_func(logits, y).item() # .item() extracts the float value from the scalar tensor...
        # ...so test_loss stays a float the whole time (tensor is not moved around in each batch). It's faster, efficient & simple
        test_acc += accuracy_fn(y, logits.argmax(dim = 1))
        # gradients are deactivated on evaluation mode
    test_loss /= len(test_dataloader)
    test_acc /= len(test_dataloader)
    end_time = timer()
    run_time = train_test_time(start_time, end_time)
    print(f"test loss : {test_loss:.4f} | test accuracy : {test_acc:2f}% | runtime = {run_time}")

### Look into MIT's introduction to deep computer vision

### Let's retry the PIMA Indian diabetese dataset with cnn before classifying to see if it works better than the base model
### Base model here is both the linear and/or non linear model.
### So fit the data through the CNN model, then fits the output to classifier since the cnn already has the linear vs non linear model.
### Let's go!!!! 

