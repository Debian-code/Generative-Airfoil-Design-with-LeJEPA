import torch.nn as nn 



class RegressionHead(nn.Module):
    def __init__(self, latent_d: int, hidden_d:int,n_layers:int,output_dim:int)->None:
        super().__init__()
        self.net=nn.Sequential()
        for i in range(n_layers):
            self.net.add_module(f"linear_{i}",nn.Linear(latent_d if i==0 else hidden_d,hidden_d))
            self.net.add_module(f"activation_{i}",nn.SiLU())
        self.net.add_module("output", nn.Linear(hidden_d, output_dim))
    def forward(self,x):
        return self.net(x)
    