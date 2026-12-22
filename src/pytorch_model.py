from torch import nn
class CropMLP(nn.Module):
    def __init__(self,input_dim,num_classes):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(input_dim,128),nn.ReLU(),nn.BatchNorm1d(128),nn.Dropout(.25),
          nn.Linear(128,64),nn.ReLU(),nn.BatchNorm1d(64),nn.Dropout(.15),nn.Linear(64,num_classes))
    def forward(self,x): return self.layers(x)
