import torch

### Start this deep learning with a simple linear regression model
### Y = ax + b 
### x and a are the parameters which are known in the begining
### but the model will adjust them based on the data
### we use weight and bias for this 

weight = 0.7
bias = 0.3

# Create
start = 0 
end = 1
step = 0.02
x = torch.arange(start, end, step).unsqueeze(dim = 1)
y = weight * x + bias 
x.ndim
y

len(x), len(y)
# Split the data into training and testing
train_split = int(0.8 * len(x))
train_split
x_train, y_train = x[:train_split], y[:train_split]
x_train.type
y_train
x_test, y_test = x[train_split:], y[train_split:]
x_test
y_test

# Make a function to plot predictions 
import matplotlib.pyplot as plt
def plot_predictions(train_data = x_train,
                     train_labels = y_train,
                     test_data = x_test,
                     test_label = y_test,
                     predictions = None):
    """ Plots data and predictions"""
    plt.figure(figsize = (10, 7))
    plt.scatter(train_data, train_labels, c = "b", s = 4, label = "training dta")
    plt.scatter(test_data, test_label, c = "g", s = 4, label = "testing dta")
    if predictions is not None:
        plt.scatter(test_data, predictions, c = "r", s = 4, label = "predictions")
    plt.legend(prop = {"size": 14})
    plt.show()

plot_predictions(x_train, y_train, x_test, y_test, test_pred)

# That said, built my firts pytorch model
### It's a linear regression model. start with a class definition
### sow we define the param ax + b = y above which describes the regresion model
### this param meter fits well with out dataset.
### if we use this parameter, there will not be a need for optimization since it's already the best
### the thing to do is to pass random param and let the model optimize to meet the parma ax+b that best fits the model
### the model is passed in the forward 
### NB: optimization is done through gradient descent and backpropagation
### requires_grad = True tells that the param can be updated by gradient descent
### forward does the computation or operation
### torch.nn, torch.nn.module, torch.optim, torch.forward then datasetandloader
### check pytorch cheat list too

from torch import nn
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1, 
                                                requires_grad = True,
                                                dtype = torch.float))
        self.bias = nn.Parameter(torch.randn(1,
                                             requires_grad = True,
                                             dtype = torch.float))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights * x + self.bias
    def __repr__(self):
        return ""
    
    
### check the contents of the model
### can use .parameters(). to check the model
torch.manual_seed(42) # this, should keep the same random param unless optimize
# Create an instance of the model
model_0 = LinearRegressionModel()
list(model_0.parameters())
# list named parameters
model_0.state_dict()
# Use torch.inference.mode() to predict
### inference mode turns off all the tracking like optimization and backpropagation
### inference mode makes the code runs faster

with torch.inference_mode():
    y_preds = model_0(x_test)
y_preds

### alternative for inference mode
y_preds = model_0(x_test)
y_preds # returns a grad function

### Measure with a loss function how poor my model is predicting
### can use pytorch build-in function cost or lost function or criterion

### The above does not predict because the model has not been trained.
### cost function gets the difference absolute mean between predicted and actual
### Can also check pytorch doc for many optimizers, sdg beeing the most widely used
### the training loop is done with evaluation at in the same loop
# Now let me train my 

model_0 = LinearRegressionModel()
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params = model_0.parameters(),
                            lr = 0.01) # stochastic gradient descent
# Looping throuch the data
epochs = 200
# track different values
epoch_count = []
loss_values = []
test_loss_values = []

for epoch in range(epochs):
    # Set the model to training mode
    model_0.train() # set all params that require gradients to require gradients
    # forward pass
    y_preds = model_0(x_train)
    loss = loss_fn(y_preds, y_train) # loss function calculate
    #print(f"loss : {loss}")
    optimizer.zero_grad() # optimize zero grad
    loss.backward() # perform backpropagation on the loss function
    optimizer.step() # perform gradient descent, accumulate the optimizer

    # test or evaluating but not learning
    model_0.eval() # turns off gradients tracking and other stuffs not needed for evaluation
    with torch.inference_mode():
        test_pred = model_0(x_test)
    test_loss = loss_fn(test_pred, y_test) #calculate the loss
    if epoch % 10 == 0:
        epoch_count.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f"epoch: {epoch} | loss: {loss} | test loss: {test_loss}")
        print(model_0.state_dict())
        
# Make a plot for the track values
import numpy as np
plt.plot(epoch_count, np.array(torch.tensor(loss_values).numpy()), label = "train loss")
plt.plot(epoch_count, test_loss_values, label = "test losss")
plt.ylabel("loss")
plt.xlabel("epochs")
plt.legend()
plt.show()

# save and load model
#rch.save
#torch.load
from pathlib import Path

model_path = Path("models")
model_path.mkdir(parents = True, exist_ok = True)
model_name = "pytorch_regression_model.pth"
model_save_path = model_path / model_name
torch.save(obj = model_0.state_dict(), 
           f = model_save_path)