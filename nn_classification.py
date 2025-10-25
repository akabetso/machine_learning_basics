import sklearn

### Make classification data and get it ready
from sklearn.datasets import make_circles
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
torch.__version__

n_samples = 1000
x, y = make_circles(n_samples, noise = 0.3, random_state = 42)
circles = pd.DataFrame({"x1" : x[:,0],
                        "x2": x[:, 1],
                        "label": y})
len(x), len(y)
# visualize
plt.scatter(x = x[:, 0],
            y = x[:, 1],
            c = y)
plt.show()
type(x)
x = torch.from_numpy(x).type(torch.float)
y = torch.from_numpy(y).type(torch.float)
type(x)
x[:5], y[:5]
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, 
                                                    y,
                                                    test_size = 0.2,
                                                    random_state = 42)
len(x_train), len(x_test), len(x_test)
 
# Build a model
class CircleModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Linear handles the shape of the data
        # nn.linear is ax + b or something with x being transpose (dot product)
        self.layer_1 = nn.Linear(in_features = 2, out_features=100) # more output features is more hiden layers, capture more patterns
        self.layer_2 = nn.ReLU()
        self.layer_3 = nn.Linear(in_features = 100, out_features = 100)
        self.layer_4 = nn.ReLU()
        self.layer_5 = nn.Linear(in_features = 100, out_features = 3)
        
    def forward(self, x):
        return self.layer_2(self.layer_1(x)) # x goes to layer 1 which then goes to layer 2
    
#####################
# z = self.layer1(x)  
# z = self.layer2(x)
# z = self.layer3(x)
### summarized by: self.layer3(self.layer2(self.layer1(x)))
  
    
    
model = CircleModel()
model.state_dict()
with torch.inference_mode():
    preds = model(x_test)
print(f"len pred: {len(preds)}, of shape {preds.shape}")
print(f"len test samples: {len(x_test)}, shape: {x_test.shape}")
print(f"\nfirst 10 predictions:\n{preds[:10]}")
print(f"\nfirst 10 labels: \n{y_test[:10]}")

# setup loss function and optimizer
### popopular optimizers are SGD and adam
#loss_fn = nn.BCELoss() # requires inputs to have gone through sigmoid(binary)
### The below will be used in the training loop
loss_fn = nn.BCEWithLogitsLoss() # combines nn.sigmoid and nn.BCELoss activation functions
optimizer = torch.optim.SGD(params = model.parameters(), lr = 0.1)

# calculate accuracy - out of 100 examples, what does our model get right
def accuracy(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    print(correct)
    acc = (correct/len(y_pred)) * 100
    return acc

###
# view the first 5 outputs(logits) of the forward pass
model.eval()
with torch.inference_mode():
    y_logits = model(x_test)[:5]
y_logits
#torch.round(y_logits) not possible because activation function must be apply first as below
y_test[:5]

###
# use the sigmoid activation function on our model logits to turn them into prediction probabilities
y_pred_probs = torch.sigmoid(y_logits) 
y_preds = torch.round(y_pred_probs)

# now include pred label but pass in full line code
y_pred_labels = torch.round(torch.sigmoid(model(x_test)[:5])) 
# y_preds predicted from eval with model params off though with x_data
# y_preds_label without training param off 

# check for equality
print(torch.eq(y_preds.squeeze(), y_pred_labels.squeeze()))
y_preds.squeeze()
y_test[:5]

# build training loop
torch.manual_seed(42)
torch.cuda.manual_seed(42)
epochs = 200
for epoch in range(epochs):
    # training
    model.train() # initialises training params
    
    # forward pass
    y_logits = model(x_train).squeeze() # get the raw data from the model
    y_pred = torch.round(torch.sigmoid(y_logits)) # turn logits to pred probs to preds labels
    # so y_pred is the predicted label because we round it from the predicted probs
    
    # calculate accurace 
    ### this BCEWithLogitsLoss() requires logits as input and it is more numerical stable loss function
    ### BCELoss does not require loss function
    loss = loss_fn(y_logits,
                   y_train)
    acc = accuracy(y_true = y_train,
                   y_pred = y_pred) # accuracy function defined above
    
    # Optimizer
    optimizer.zero_grad()
    
    # loss backward (backpropagation)
    loss.backward()
    
    # testing
    model.eval()
    with torch.inference_mode():
        # forward pass
        test_logits = model(x_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        
        # calculate the test lost and accuracy
        test_loss = loss_fn(test_logits,
                            y_test)
        test_acc = accuracy(y_true = y_test,
                            y_pred = test_pred)
        
        # print output
        if epoch % 10 == 0:
            print(f"epoch : {epoch} | loss : {loss:.5f}, acc : {acc:.2f}% | test loss : {test_loss:.5f}, test acc: {test_acc:.2f}%")
            

model.state_dict()
circles.label.value_counts()
# investigate why model is not learning
### from the model the guty imported to check, ah!
### add more layer or moe hidden layer

### prepare data to see if it fits a straight line
weight = 0.7
bias = 0.3
start = 0
end = 1
step = 0.01
# Create data
x_regression = torch.arange(start, end, step).unsqueeze(dim = 1)
y_regression = weight * x_regression + bias # here is the linear regression formula

#check the data
print(len(x_regression))
x_regression[:5], y_regression[:5]
train_split = int(0.8 * len(x_regression))
x_train_regression, y_train_regre = x_regression[:train_split], y_regression[:train_split]
x_test_regression, y_test_regression = x_regression[train_split:], y_regression[train_split:]

#### I don't know why I mage the above but let's make a different model to fit the linear parma
model2 = nn.Sequential(
    nn.Linear(in_features=1, out_features=10, bias = True),
    nn.Linear(in_features=10, out_features=10, bias = True),
    nn.Linear(in_features=10, out_features=1, bias = True)
)
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params=model2.parameters(), lr = 0.1)

# train new model
torch.manual_seed(42)
epochs = 1000

for epoch in range(epochs):
    #initialize training param
    y_pred = model2(x_train_regression)
    loss = loss_fn(y_pred, y_test_regression)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    model2.eval()
    with torch.inference_mode():
        t_pred = model2(x_test_regression)
        t_loss = loss_fn(t_pred, y_test_regression)
        
    print(f"epoch {epoch} | loss : {loss:.5f} | test loss: {t_loss:.5f}")
    
## some useless error but the above was just to test if the model works on a linear dataset which it does.

# Now what we have to do here is non linearity.

####################################
#### Let's rebuild a non linearity model. I will first try byself and see.

samples = 1000
x_data, y_data = make_circles(samples, noise = 0.03, random_state = 42)

##  see data
plt.scatter(x_data[:,0], x_data[:,1], c = y_data, cmap = plt.cm.RdYlBu)
plt.show()

data_circle = pd.DataFrame({"x1" : x_data[:,0],
                            "x2" : x_data[:,1],
                            "label" : y_data})

# split data
split_data = int(0.8 * len(x_data))
x_train_data, y_train_data = x_data[0:split_data, 0], x_data[0:split_data:,1]
x_test_data, y_test_data = x_data[split_data:10000, 0], x_data[split_data:10000, 1]
y_train_data.shape
x_test_data.shape

### covert to tensor
x_train_data = torch.from_numpy(x_train_data).float()
y_train_data = torch.from_numpy(y_train_data).float()
x_test_data = torch.from_numpy(x_test_data).float()
y_test_data = torch.from_numpy(y_test_data).float()

# resplit data
from sklearn.model_selection import train_test_split
x =torch.from_numpy(x_data).type(torch.float)
y = torch.from_numpy(y_data).type(torch.float)
x_train_data, x_test_data, y_train_data, y_test_data = train_test_split(x,
                                                                        y,
                                                                        test_size=0.2,
                                                                        random_state=42)

# Mmmmmmmmmmmmmmmmmmmmmmooooooooddddeeeelll
class circle_model(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(in_features = 2, out_features = 10)
        self.layer2 = nn.Linear(in_features = 10, out_features= 10)
        self.layer3 = nn.Linear(in_features = 10, out_features = 1)
        self.relu = nn.ReLU()
        # self.sigmoid = nn.sigmoid()
        
        # forward pass
    def forward(self, x):
         #return self.relu(self.layer3(self.layer2(self.layer1(x))))
         return self.layer3(self.relu(self.layer2(self.relu(self.layer1(x)))))
         
model = circle_model()     

## set up optimiser and loss function
loss_fn = nn.BCEWithLogitsLoss()   
optimiser = torch.optim.SGD(model.parameters(), lr = 0.1)

### Training the modell
torch.manual_seed(42)

# data on cpu as no gpu on device
epochs = 2000

for epoch in range(epochs):
    model.train()
    
    #forward pass
    y_logits = model(x_train_data).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits)) # logits (moel out) -> prediction probabilities -> prediction labels
    
    # calculate the loss
    loss = loss_fn(y_logits, y_train_data) # BCEwithlogitsloss (takses in logits as first inputs)
    acc = accuracy(y_true = y_train_data,
                   y_pred = y_pred)
    
    optimiser.zero_grad()
    
    loss.backward()
    
    optimiser.step()
    
    model.eval()
    with torch.inference_mode():
        test_logits = model(x_test_data).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        
        test_loss = loss_fn(test_logits, y_test_data)
        test_acc = accuracy(y_true= y_test_data, y_pred = test_pred)
        
    print(f"epoch : {epoch} | loss: {loss:.4f} | acc: {acc:.4f}% | test loss: {test_loss:.4f} | test acc : {test_acc:.4f}%")
        
# NIceeee predictions seems to be learning with this model!
#### Evaluate model
#make predictions (observe prediction vs test data)
model.eval()
with torch.inference_mode():
    y_pred = torch.round(torch.sigmoid(model(x_test_data))).squeeze()
y_pred.shape
y_pred[:10]
y_test_data[:10]

# plot data
#### Do it yourself when you have. descision boundarty plot
 
 
####### First I will redo the above myself just to makesure I understand all the steps
#### Gooooooooood!

# first make data
sample = 10000
a, b = make_circles(sample, noise = 0.025, random_state= 42)
# convert to tensor
a = torch.from_numpy(a).float()
b = torch.from_numpy(b).float()
# split data into train and test
from sklearn.model_selection import train_test_split
a_train, a_test, b_train, b_test = train_test_split(a,
                                                    b,
                                                    test_size=0.2,
                                                    random_state=42)
a_train.shape
b_test.shape

# Good! Now the model
class new_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(in_features=2, out_features=10)
        self.layer2 = nn.Linear(in_features=10, out_features=10)
        self.layer3 = nn.Linear(in_features=10, out_features=1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        return self.layer3(self.relu(self.layer2(self.relu(self.layer1(x)))))
      
# isntiate the model
model = new_model()  
model

# first see the dataset you created
plt.scatter(a[:,0], a[:,1], c = b, cmap = plt.cm.RdYlBu)
plt.show()

# define loss function and optimiser
loss_func = nn.BCEWithLogitsLoss()
optimiser = torch.optim.SGD(model.parameters(), lr = 0.1)

# training
epochs = 2000

# init training outsite to save repetitve print
model.train()    
for epoch in range(epochs):
    
    #forward()
    logits = model(a_train).squeeze()
    pred = torch.round(torch.sigmoid(logits))

    # calculate loss 
    loss_f = loss_func(logits, b_train)
    acc = accuracy(y_true = b_train,
                   y_pred = pred)
    
    optimiser.zero_grad()
     
    loss_f.backward()
    
    optimiser.step()
    
    print(f" loss : {loss_f:.4} | acc : {acc:2f}%")
    
# evaluate data
model.eval()
with torch.inference_mode():
    pred = torch.round(torch.sigmoid(model(a_test))).squeeze()
pred[:10]
b_test[:10]
### sigmoid get's the output and set the descision baoundary for a binary classification,
### rounds rounds it up to 0 or 1.

## Alllllll goooood. love my model just above. it does have shit beauty
# the eval as I learn is used in the training loop only to get more insight for model's learning.
# but during deployment no eval in the training loop

############################
# build a combined model for linear and non linear
# define a linear data
a = torch.arange(-10, 10, 1, dtype = torch.float32)
plt.plot(a)
plt.show()
plt.plot(torch.relu(a))
plt.show()

# let's define or make a relu function to replace torch.relu just to see hahahah!
def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.tensor(0), x) # inputs must be tensors
relu(a)
plt.plot(relu(a))
plt.show()

#### See the sigmoid function 
# sigmoid = 1\(1+exp(-x))
def sigmoid(x):
    return 1 / (1 + torch.exp(-x))
sigmoid(a)
plt.plot(sigmoid(a))
plt.show()

######## Thanks man, the above is amazing for binary classification
#################### now let's move to a multiclass classification
## look at the architechture of classification models


