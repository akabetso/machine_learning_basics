### Let's make a simple model for the wisconsin toy breast cancer dataset
from sklearn.datasets import load_breast_cancer
from torch import nn
import torch

data = load_breast_cancer()
x, y = data.data, data.target
x.shape
y.shape
x.ndim

### See the data
import matplotlib.pyplot as plt
### plt.scatter(x) : in this data, each sample lives in 30 dimensional space so plt.scatter only plots in 2D
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
x_pca = pca.fit_transform(x)

plt.scatter(x_pca[:, 0], x_pca[:, 1], c=y, cmap="coolwarm", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA projection of 30D data")
plt.colorbar(label="Class")
plt.show()
## Looking at the data, it's beautiful to see how they exist in a low dimensional space. label 1 are more...
## ...organized together while lable 0 are moe scattered. the nice thing is that they part of it overlays but models can definetly seperates this features.

### plotting with t_SNE
from sklearn.manifold import TSNE
x_tsne = TSNE(n_components=2, random_state=42).fit_transform(x)

plt.scatter(x_tsne[:, 0], x_tsne[:, 1], c=y, cmap="coolwarm", alpha=0.7)
plt.title("t-SNE projection of 30D data")
plt.colorbar(label="Class")
plt.show()
# t-SNE captures well the data but it happens to normalize before outputing as extremities or outliers are broken

## now build the model
### the dataset is a binary classification

class breastCancer(nn.Module):

    def __init__(self, input, hidden_units, output):
        """
        here is toy dataset of breast cancer from the wilconsin dataset. 
        it has two lables so it's a binary classification.
        we will use the linear and non linear model for this process.
        """
        super().__init__()
        self.stack_layer = nn.Sequential(
            nn.Linear(in_features=input, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output)
        )
    def forward(self, x):
       return self.stack_layer(x)


input = 30 # 30 points per sample
hidden_units = 100
output = 1 # number of classes are two

# Istantiate model
model = breastCancer(input, hidden_units, output)
model 



### Now let us split the dataset into training and testing
## First convert to tensor

### Before splitting, data seems to unstable (exist betweewn fractions to hundreds, some features will dominate others)
### Because of this, there's the need to normalized or scaled before splitting. let's apply the z-score scalling and see.
### I already trained without normalizing but data is stuck in training, no learning!
### z-score takes each value and substract the mean and devide by the standard deviation

# convert to tenosr before nomrlazing
x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

mean = x.mean(dim=0, keepdim=True)
std = x.std(dim=0, keepdim=True)
x_norm = (x - mean) / std

### Now that data has been z-scaled, let's split build model and train.




## split
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_norm,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)
x_train.shape
y_test.shape
y_train.shape

### Now model is built, dataset is ready, let's select loss function and optimizers
### Since it's a binary classification will use the BCELoss
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

## Let's test the model
model.eval()
with torch.inference_mode():
    logits = model(x_train).squeeze()
logits.shape
pred = torch.round(torch.sigmoid(logits))
pred.shape

### All good!!!! 
# Now let's train the model
epochs = 1500
model.train()
from helper_functions import accuracy_fn
for epoch in range(epochs):
    
    logits = model(x_train).squeeze()
    pred = torch.round(torch.sigmoid(logits))

    loss = loss_fn(logits, y_train)
    acc = accuracy_fn(y_train, pred)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"epoch : {epoch} | loss : {loss:.4f} | accuracy : {acc:.2f}%")

## after training data is still stuck during training. I think we should do something else as normalization did not make it any better!
## Let's increase the hidden units to 100 (move from 10 to 100) to see if there are any difference
## Test trainingh output
## by increasing the number of layers it worked!!! hooray, let's test and see!!! attended 100% in 1200 epochs 
model.eval()
with torch.inference_mode():
    logits = model(x_test).squeeze()
pred = torch.round(torch.sigmoid(logits))
pred[0:10]
y_test[0:10]
accuracy_fn(y_test, pred) # accuracy works 97% on the test dataset.

### while the z-score normalization worked, let's try without normalization and see what we get!!!f
# Let's re take the data and see! 
data = load_breast_cancer()
x, y = data.data, data.target

# convert to tensor
x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

a_train, a_test, b_train, b_test = train_test_split(x,
                                                    
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)
a_train.shape
a_test.shape
b_train.shape
b_test.shape

# Now rerun the model from above and test the output first
# rerun model aabove
# test output
model.eval()
with torch.inference_mode():
    logits = model(a_test).squeeze()
pred = torch.round(torch.sigmoid(logits))
pred ## okay the output is completely different from the training input so model has to be trained, because as we ran it we reseted the param!
b_test
accuracy_fn(b_test, pred)

### an easy way would have been to make a training loop function, but let's just redo!
### All good!!!! 
# Now let's train the model
epochs = 1500
model.train()
for epoch in range(epochs):
    
    logits = model(a_train).squeeze()
    pred = torch.round(torch.sigmoid(logits))

    loss = loss_fn(logits, b_train)
    acc = accuracy_fn(b_train, pred)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"epoch : {epoch} | loss : {loss:.4f} | accuracy : {acc:.2f}%")

## So without normalization but hidden layers increased, it trains very much poorly or in other words it's stuck in trainning!!!
#so normalization like z-scaled or log transform will be efficient!!!

