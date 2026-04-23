import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from helpers.loss import CustomLoss
from helpers.metrics import compute_mse, compute_position_error, compute_rotation_error, compute_combined_error
from datasets import prepare_dataset
from visualizer import plot_linear_trajectory
import numpy as np


def convert_to_tensor(data, device="cpu"):
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data).float().to("cpu")
    return torch.tensor(data, dtype=torch.float32).to("cpu")

class MLP(nn.Module):
    def __init__(self, input_size=6, hidden_sizes=[128, 64], output_size=6):
        """
        Initialize a Multi-Layer Perceptron (MLP) neural network.

        Args:
            input_size (int, optional): The number of input features. 
            hidden_sizes (list, optional): A list of integers representing the number of neurons 
                in each hidden layer. 
            output_size (int, optional): The number of output neurons. 

        Description:
            Constructs an MLP with the specified architecture. The network consists of:
            - An input layer that maps from input_size to the first hidden layer
            - Hidden layers with ReLU activation functions between them
            - An output layer with no activation function
            
            All layers are stored in a Sequential container accessible via self.network.
        """
        super(MLP, self).__init__()
        layers = []

        #FILLOUT 
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.network = nn.Sequential(*layers)


    def forward(self, x):
        return self.network(x)

    def fit(
         self,
         X_train,
         y_train,
         lr=0.001,
         batch_size=32,
         epochs=100,
         device="cpu",
         X_val=None,
         y_val=None,
     ):

         # Convert to tensors
         X_train_tensor = convert_to_tensor(X_train, device)
         y_train_tensor = convert_to_tensor(y_train, device)

         # Create data loaders
         train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
         train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

         # Initialize model, loss, and optimizer
         criterion = CustomLoss(position_weight=1.0, rotation_weight=1.0)
         optimizer = torch.optim.Adam(self.parameters(), lr=lr)

         # History for epoch-level plots (Section 3.3 Deliverables 2 & 3)
         self.history = {"train_loss": [], "val_loss": [], "val_pos": [], "val_rot": [], "val_comb": []}

         # Training loop

         #### Your CODE STARTS HERE ####
         self.train()
         for epoch in range(epochs):
             epoch_loss = 0.0
             for xb, yb in train_loader:
                 optimizer.zero_grad()
                 preds = self(xb)
                 loss = criterion(preds, yb)
                 loss.backward()
                 optimizer.step()
                 epoch_loss += loss.item()

             train_loss = epoch_loss / len(train_loader)
             self.history["train_loss"].append(train_loss)

             if X_val is not None and y_val is not None:
                 val_preds = self.predict(X_val)
                 self.history["val_loss"].append(compute_mse(val_preds, y_val))
                 self.history["val_pos"].append(compute_position_error(val_preds, y_val))
                 self.history["val_rot"].append(compute_rotation_error(val_preds, y_val))
                 self.history["val_comb"].append(compute_combined_error(val_preds, y_val))

             if (epoch + 1) % 10 == 0:
                 print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f}")

         #### Your CODE ENDS HERE ####


         return self

    def predict(self, X, device="cpu"):
        X_tensor = convert_to_tensor(X, device)
        self.eval()
        with torch.no_grad():
            y_pred = self(X_tensor).cpu().numpy()
        return y_pred   

if __name__ == "__main__":

    # Load and prepare data
    X_train, X_test, y_train, y_test = prepare_dataset("data/ur10_dataset.csv")

    model = MLP().to("cpu")

    # Train model
    model.fit(
        X_train.values,
        y_train.values,
        lr=0.001,
        batch_size=32,
        epochs=100,
        device="cpu",
    )

    plot_linear_trajectory(model)