### Here, learning to build a multi-classification
### start with basics
## Make a toy multi-class dataset to start with

import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs # to make a toy multi data
from sklearn.model_selection import train_test_split

# set the hyperparams for data creation
num_classes = 4
num_features = 2
random_seed = 42
samples = 1000

# create multi-class data
x_blob, y_blob = make_blobs(n_samples = samples,
                            n_features = num_features,
                            centers = num_classes,
                            cluster_std = 1.5, # give the clusters a bit shake up
                            random_state = random_seed)

## convert from numpy to tensor
x_blob = torch.from_numpy(x_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor) # move from float to long to avoid error in the training loop

# split train and test dataset
x_blob_train, x_blob_test, y_blob_train, y_blob_test = train_test_split(x_blob,
                                                                        y_blob,
                                                                        test_size=0.2,
                                                                        random_state=random_seed)

x_blob_train.shape
y_blob_test.shape
# Now visualize data
plt.figure(figsize=(10, 7))
plt.scatter(x_blob[:, 0], x_blob[:, 1], c = y_blob, cmap = plt.cm.RdYlBu)
plt.show()

#### AAAALLLLLLLLllll gooooooodddddddddddddd
# now proceed with multi-classs classification model
from torch import nn
class BlopModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units = 8):
        """Initializes multi-class classification
        Args :
            input features (int): number of input to the model
            output_features (int): numver of outputs features or classes
            hidden_units (int): number of hidden units between layers, default is 8
        return :
        
        Exemple:
        """
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features)
            ) # when you define the init in order, fowrard pas does not need order
    
    def forward(self, x):
        return self.linear_layer_stack(x) # sequential order already defined above
    
torch.unique(y_blob_train)

model = BlopModel(input_features = 2, 
                  output_features = 4,
                  hidden_units = 8)
model

### create a lost function and an optimiser for multi-class classification.
# for loss functions we have both binary and multi-class cost function
# cross entropy works well as cost function for multi-class
# keep in mind imbalance dataset for which the weight param comes in for the cross entropy loss

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model.parameters(),
                            lr = 0.1) # optimiser works the same for binary and multi classification
# test the model before training
model.eval()
with torch.inference_mode():
    # while testing, here we cannot use sigmoid because this is not a binary classification
    # sigmoid is an activation
    # so we use an activation function for multi-class classification with softmax
    logits = model(x_blob_test)


## convert model output logits to prediction probabilities
pred_probs = torch.softmax(logits, dim=1)
## see and compare the outputs
print(logits[:5])
print(pred_probs[:5])

## to understand softmax!
## softmax(xi) = exp(xi) \ sumj(exp(xj))
## for example:
torch.sum(pred_probs[0]) #in this case this values are summed to 1.
# meaning the valuses ranges between 0 to 1 as probability values
## >>> print(pred_probs[:5])
## tensor([[0.1780, 0.2911, 0.3911, 0.1397],
##        [0.2224, 0.2764, 0.3371, 0.1641],
##        [0.1236, 0.2015, 0.6116, 0.0634],
##        [0.1987, 0.2622, 0.3540, 0.1852],
## Here above is an example of predictable probabilies from the model outputs (logits)
## in this case each element has 4 outputs that...
## ...represent how close the model thinks it is to the the prediction
## first element is 0.017 to the first class, 0.29 to the second rith up to 0.1397 to the last class related
## so when you use softmax it gets the number that is most likely,,,
## ...closser to the expected number as the predicted class for tha sample. 
## line for example witll outputs 2, let's see this!
torch.argmax(pred_probs[0]) # returns 2 as described

## now let's convert it to prediction labels
preds = torch.argmax(pred_probs, dim = 1) # provides output in label format for all the samples
preds 

## define the accuracy function
# calculate accuracy - out of 100 examples, what does our model get right
def accuracy(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    #print(correct)
    acc = (correct/len(y_pred)) * 100
    return acc


# Now that we understand how to convert model output to predictables, let's train the model
## Model training loop

torch.manual_seed(42)
epochs = 100

model.train()
for epoch in range(epochs):
    
    #forward pass
    logits = model(x_blob_train)
    pred = torch.softmax(logits, dim = 1).argmax(dim=1)
    
    loss = loss_fn(logits, y_blob_train)
    acc = accuracy(y_true = y_blob_train,
                   y_pred = pred)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # I'll leave the eval out
    # to avoid the model class being copied in the training output
    if epoch % 10 == 0:
        print(f"epoch : {epoch} | loss : {loss:.4f} acc : {acc:.2f}%")

# the code above does not implement for float, so let's see what to do
logits.dtype
y_blob_train.dtype

# visualization
# make predictions
model.eval()
with torch.inference_mode():
    logits = model(x_blob_test)
pred = torch.softmax(logits, dim=1).argmax(dim=1)

# observe data vs predicted
y_blob_test
pred
model.state_dict()
########## yeah, it's all gooooooodddddddddd!!!!!!!!!!!!
###build a  baoundary seperation function to view seperation
# this model works well with both linear and non linear model.

### the good thing about this models is that it generates it's weigth byitself. 
# you don't neet to define them but it does define it by itself and use it on the new dataset




#############################################
############### Let's cover a few more classification matrix
### look at the article beyond accruracy precesion and recall, mostly for imbalance datasets
### https://medium.com/data-science/beyond-accuracy-precision-and-recall-3da06bea9f6c
### if you increase precision, you lower recall or vice versa
### things to condsider are 
### 1) accuracy -> good for metric classification problem, not the best for imbalance problems
##### which is (tp + tn) \ (tp + tn + fp + fn)
### 2) precision -> higher precision leads to less false positives
##### which is tp \ (tp + fp)
### 3) recall -> hihger recall leads to less false negatives 
##### which is tp\(tp+fn)
### 4) f1-score combines precision and recall, good for overall metric for a classification model
##### which is 2((precision . recall) \ (precision + recall))
### 5) confusion matrix used when comparing predictions to true labels to find where models gets confused, can be hard with large num of classes

### see torch metrics for lots of pytorch metrics
### pip install torchmetrics and import Accuracy for example torchmetric_accuracy(pred, y_blob_test)

####### So do some exercises and move tho computer vision with cnn




