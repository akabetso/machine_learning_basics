# Let's build a binary classification from the...
# ...learnpytorch.io classification section exercise.
import torch
import matplotlib.pyplot as plt

# start with the make_moons() dataset
samples = 1000
from sklearn.datasets import make_moons
x, y = make_moons(samples, noise = 0.2, random_state=42)
x.shape
y.shape
# visualize data
plt.scatter(x[:,0], x[:,1], c=y, cmap=plt.cm.RdYlBu)
plt.show()
### Wow it's such a nice dataset, kind of spiral intertwined
# Convert data to tensors before splitting
x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

# split model from sklearn train_test_split modul
from sklearn.model_selection import train_test_split
x_data, x_test, y_data, y_test = train_test_split(x,
                                                  y,
                                                  test_size=0.2,
                                                  random_state=42)
x_data.shape
y_test.shape
tt = x_data.squeeze()
tt.shape

# Now build model. We will start with a simple linear and non linear model

from torch import nn
class spiral_model(nn.Module):
    def __init__(self):
        """ 
        For this dataset, we have two ouputs only,
        So we build a model for binary classification only.
        Since binary clasification, we don't need to pass in parameters in the init above.
        """
        super().__init__()
        self.stack_linear_layer = nn.Sequential(
            nn.Linear(in_features=2, out_features=10),
            nn.ReLU(),
            nn.Linear(in_features=10, out_features=10),
            nn.ReLU(),
            nn.Linear(in_features=10, out_features=1)
        )
    
    # forward pass
    def forward(self, x):
        return self.stack_linear_layer(x)

# Istantiate the model
model = spiral_model()
model

# all goooooddddd!!!!!!!!!!!! 
# Now select lost function and optimiser.
##### for optimizer, I will use sgd.
##### for lost function, I will try with the binary logits lost function and see if it works

loss_function = nn.BCEWithLogitsLoss()
### Don't forget to pass the model param and learning rate in the optimizer for it to be optimize based on the lr
optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

#### Test the output first and see what you get
model.eval()
with torch.inference_mode():
    logits = model(x_data).squeeze()
logits.shape
pred = torch.round(torch.sigmoid(logits))
pred
#### all gooodddd! the above test eval helps us see how the model raw output (logits)...
#### ... gets converted into labels (probability output between 0 and 1 and then... 
#### ...rounds it up to the neareast 1 or 0 for a binary classification)

# define our lost function to use eval the model's training learning
def accuracy(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    #print(correct)
    acc = (correct/len(y_pred)) * 100
    return acc


# Now let's train the model
epochs = 1500 # Here 1500 gives an acc of 97%

# trainin loop
model.train()
for epoch in range(epochs):
    # intialise model training param outside to avoid repeatitive model intentiating

    # forward pass
    logits = model(x_data).squeeze()
    pred = torch.round(torch.sigmoid(logits))
    
    ### remember this model of the loss fn (nn.BCEWithLogitsLoss()) takes logits and y_data
    loss = loss_function(logits, y_data)
    acc = accuracy(y_data, pred)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if epoch % 10 == 0:
        print(f"epoch : {epoch} | loss {loss:.4f} | accuracy : {acc:.2f}%")
    
    
### all good we have an accuracy of 97%
# let's observe model behavior on test data
model.eval()
with torch.inference_mode():
    logits = model(x_test).squeeze()
logits
pred = torch.round(torch.sigmoid(logits))
pred

## observe true data vs predicted
print(y_test)
print(pred)

### ALLLLLLLL gooooooooooodddddddddddddd!!!!!!!
# when you have time make a function to visualize the baoundary seperation

############ Excercise two replicate torch tanh

def tanh(x):
    tanh_fn = ((torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x)))
    return tanh_fn

tanh_x = tanh(x_data)
tanh_x.shape
plt.scatter(tanh_x[:,0], tanh_x[:,1], c = y_data, cmap = plt.cm.RdYlBu)
plt.show()
## well reproduced. 

################## Excercise 3
# Code for creating a spiral dataset from CS231n
import numpy as np
N = 100 # number of points per class
D = 2 # dimensionality
K = 3 # number of classes
a = np.zeros((N*K,D)) # data matrix (each row = single example)
b = np.zeros(N*K, dtype='uint8') # class labels
for j in range(K):
  ix = range(N*j,N*(j+1))
  r = np.linspace(0.0,1,N) # radius
  t = np.linspace(j*4,(j+1)*4,N) + np.random.randn(N)*0.2 # theta
  a[ix] = np.c_[r*np.sin(t), r*np.cos(t)]
  b[ix] = j
# lets visualize the 
a.shape
b.shape
a
b
plt.scatter(a[:, 0], a[:, 1], c=y, s=40, cmap=plt.cm.Spectral)
plt.show()

### Convert data to tensor
a = torch.from_numpy(a).type(torch.float)
a.dtype
b = torch.from_numpy(b).type(torch.LongTensor)
b.dtype

# split data 
a_train, a_test, b_train, b_test = train_test_split(a,
                                                    b,
                                                    test_size=0.2,
                                                    random_state=42)

# build model
random_state = 42
hidden_layers = 10
input = 2
output = 3 # three labels expected
class multiSpiral(nn.Module):
    def __init__(self, input, hidden_layers, output):
        """
        this model is for multiclassification of a multsipiral dataset
        wo we will use a multi class activation function softmax
        loss function too will include a multi loss function crossentropy
        optimiser stays the same but this time we can try the adam function
        define input and output parameters
        """
        super().__init__()
        self.stack_linear_layer = nn.Sequential(
            nn.Linear(in_features=input, out_features=hidden_layers),
            nn.ReLU(),
            nn.Linear(in_features=hidden_layers, out_features=hidden_layers),
            nn.ReLU(),
            nn.Linear(in_features=hidden_layers, out_features=output)
        )
        
    # forward
    def forward(self, x):
        return self.stack_linear_layer(x)
# instantiate model
model = multiSpiral(input, hidden_layers, output)
model

# define loss function and optimizer
loss_func = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.1)
#optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)

# test model
model.eval()
with torch.inference_mode():
    logits = model(a_train).squeeze()
logits
pred = torch.softmax(logits, dim = 1).argmax(dim=1)
pred
accuracy(b_train, pred) # 35 very poor, hasn't been train or by try and error

# now model works, proceed with training
epochs = 2000

model.train()
for epoch in range(epochs):
    
    # forward 
    logits = model(a_train).squeeze()
    pred = torch.softmax(logits, dim = 1).argmax(dim=1)
    
    loss = loss_func(logits, b_train)
    acc = accuracy(b_train, pred)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if epoch % 10 == 0:
        print(f"epoch : {epoch} | loss : {loss:.4f} | accuracy : {acc:.2f}%")
        
## seee
model.eval()
with torch.inference_mode():
    logits = model(a_test).squeeze()
pred = torch.softmax(logits, dim = 1).argmax(dim=1)
pred
b_test
accuracy(b_test, pred)

### hooray, training more than 99% with adam and 98% with sgd. 