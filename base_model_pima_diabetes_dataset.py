### Here, in another practice we get diabetes dataset from indian and try to play on it.
### Data from 768 patiens and 8 clinical feautures.

import kagglehub # use the kaggle library to download the data
import os
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import nn

path = kagglehub.dataset_download("uciml/pima-indians-diabetes-database")
os.listdir(path) 
# get the full path and pass it to a dataframe or vector
diabetes_path = os.path.join(path, "diabetes.csv")
data_df = pd.read_csv(diabetes_path)

## Now from the df get the values fro training and testing
y = data_df["Outcome"].values
y.shape

x = data_df.drop("Outcome", axis = 1).values
x.shape
 
## Now let's see the values
## let's see into the data with both pca and t-SNE
from sklearn.decomposition import PCA

pca = PCA(n_components=2) # n_components defines the numver of principal components
x_pca = pca.fit_transform(x)

plt.scatter(x_pca[:, 0], x_pca[:, 1], c=y, cmap="coolwarm", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA projection of 30D data")
plt.colorbar(label="Class")
plt.show()

### the dataset is scattered and has outliers, none of the clases defined within itself. 
## Don't forget it is binary classification as it exist between zeros and ones
## Let's obersve with t-SNE, which normalizes before outputing.
from sklearn.manifold import TSNE

x_tsne = TSNE(n_components=2, random_state=42).fit_transform(x)

plt.scatter(x_tsne[:, 0], x_tsne[:, 1], c=y, cmap="coolwarm", alpha=0.7)
plt.title("t-SNE projection of 30D data")
plt.colorbar(label="Class")
plt.show()
### with t-sne, we see the data is well seperated into clusters, normalized too, but the classes remain mixed with...
### ...which represent a true biological datasets!

## Well, dataset is ready let's proceed with splitting, model, param selction, trianing and validation.
## First convert to tensor
x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)
x.shape

## Based on pca that shows the row data, and it has outliers, I will like to normalize before proceeding.
# let's normalize with z-scale
mean = x.mean(dim=0, keepdim=True)
std = x.std(dim=0, keepdim=True)
x_norm = (x - mean) / std

## Now let's split
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_norm,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)
x_train.shape
x_test.shape

class diabetes(nn.Module):
    def __init__(self, input, hidden_units, output):
        """
        Here, we have a model that predicts normalized diabetes data.
        The model inovles basic parameters and organization inlucing linear and non linear models
        we start with 50 hidden layers
        """
        super().__init__()
        self.stack_layer = nn.Sequential(
            nn.Linear(in_features=input, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output)
        )

    # Forward pass
    def forward(self, x):
        return self.stack_layer(x)

    
### Always test model just to be sure
#First instantiate model
input = 8 # 8 features per sample so 8 dimensions
hidden_units = 128
output = 1 # binary classification
model = diabetes(input, hidden_units, output)
model

model.eval()
with torch.inference_mode():
    logits = model(x_train).squeeze()
pred = torch.round(torch.sigmoid(logits))
pred ## good we have the expexted output so good!! now proceed with param selection
accuracy_fn(y_train, pred)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.1)

# Build training
from helper_functions import accuracy_fn
epochs = 300
model.train()
for epoch in range(epochs):

    logits = model(x_train).squeeze()
    pred = torch.round(torch.sigmoid(logits))

    loss = loss_fn(logits, y_train)
    acc = accuracy_fn(y_train, pred)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"epoch : {epoch} | loss : {loss:.4f}, accuracy : {acc:2f}%")

model.eval()
with torch.inference_mode():
    logits = model(x_test).squeeze()
pred = torch.round(torch.sigmoid(logits))
pred[0:30]
y_test[0:30]
accuracy_fn(y_test, pred)

### why copying, testing the values training with 1500 epochs gives this : 72.07792207792207
### trianing with the same parameeters, but twice epoch and have this : 70.77922077922078
### so there's a 2% reduction in the evaluation on the test data while training evaluation on seen data moved from 85% to 93%
### We can try two easy adjustment and see if it makes things better, increase the hidden units or change to adam optimizer
### I increased the hidden units to 100, just a 1% change but same pattern as above
### I then increased to 1000 hidden units, run time higher, training eval hits100% faster eval on test data stays the same 70%
### So basically this model is not accurate on this kind of data.
### and the reason is because this data when you observed with pca, the some of them are embeded in the same dimensional space
### a different mechanism will be needed to seperate them for better prediction.
### ...Adam doesn't work as well. let's try something else.


### Let's try a log transform before moving to something else
##### Well same results. Tomorrow try the bayes and naive bayes model.

