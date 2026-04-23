import numpy as np
from helpers.metrics import compute_mse, compute_position_error, compute_rotation_error
from datasets import prepare_dataset
from visualizer import plot_linear_trajectory


class SGDLinearRegression:
    """Linear regression implementation using stochastic gradient descent optimization.

    Attributes:
        weights (np.ndarray): Model weights
        bias (np.ndarray): Model bias
        lr (float): Learning rate for gradient descent

    Methods:
        fit(X, y): Train model using mini-batch SGD
        predict(X): Make predictions on new data

    Example:
        >>> model = SGDLinearRegression(learning_rate=0.01)
        >>> model.fit(X_train, y_train, batch_size=32, epochs=100)
        >>> y_pred = model.predict(X_test)
    """
    def __init__(self, learning_rate=0.01):
        """Initialize the SGD linear regression model."""
        self.lr = learning_rate
        self.weights = None
        self.bias = None
        self.train_losses = []


    def _initialize_parameters(self, input_dim, output_dim):
        """Initialize model weights and bias.

        Args:
            input_dim (int): Number of input features
            output_dim (int): Number of output dimensions
        """
        # pass
        self.weights = np.zeros((input_dim, output_dim), dtype=float)
        self.bias = np.zeros((output_dim,), dtype=float)

        

    def _compute_loss(self, y_pred, y_true):
        """Compute MSE loss between predictions and targets.

        Args:
            y_pred (np.ndarray): Model predictions
            y_true (np.ndarray): Ground truth values

        Returns:
            float: MSE loss value
        """
        #pass
        return np.mean((y_pred - y_true) ** 2)


    def _compute_gradients(self, X, y_true, y_pred):
        """Compute gradients for weights and bias.

        Args:
            X (np.ndarray): Input features
            y_true (np.ndarray): Ground truth values
            y_pred (np.ndarray): Model predictions

        Returns:
            tuple: Weight gradients and bias gradients
        """
        #pass
        batch_size = X.shape[0]
        err = (y_pred - y_true)  

        dW = (2.0 / batch_size) * (X.T @ err)        
        db = (2.0 / batch_size) * np.sum(err, axis=0) 
        return dW, db


    def fit(self, X, y, batch_size=32, epochs=100):
        """Train model using mini-batch SGD.

        Args:
            X (np.ndarray): Training features of shape (n_samples, n_features)
            y (np.ndarray): Target values of shape (n_samples, n_outputs)
            batch_size (int): Mini-batch size for SGD
            epochs (int): Number of training epochs
        """
        #pass
        n_samples, input_dim = X.shape
        output_dim = y.shape[1]

        self._initialize_parameters(input_dim, output_dim)
        self.train_losses = []

        for epoch in range(epochs):
            # Shuffle each epoch
            idx = np.random.permutation(n_samples)
            X_shuf = X[idx]
            y_shuf = y[idx]

            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                Xb = X_shuf[start:end]
                yb = y_shuf[start:end]

                y_pred = Xb @ self.weights + self.bias
                loss = self._compute_loss(y_pred, yb)

                dW, db = self._compute_gradients(Xb, yb, y_pred)

                # SGD update (Lecture 2: θ := θ - α * ∇θ L)
                self.weights -= self.lr * dW
                self.bias -= self.lr * db

                epoch_loss += loss
                n_batches += 1

            epoch_loss /= max(n_batches, 1)
            self.train_losses.append(epoch_loss)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Train MSE: {epoch_loss:.6f}")


    def predict(self, X):
        """Make predictions for given input features.

        Args:
            X (np.ndarray): Input features of shape (n_samples, n_features)

        Returns:
            np.ndarray: Predicted values of shape (n_samples, n_outputs)
        """
        #pass
        if self.weights is None or self.bias is None:
            raise ValueError("Model not fitted. Call fit(X, y) first.")
        return X @ self.weights + self.bias



if __name__ == "__main__":
    use_engineered_features = True 


    #############Your CODE STARTS HERE##############

    # Load data
    X_train, X_test, y_train, y_test = prepare_dataset("data/ur10_dataset.csv")

    # Convert to numpy
    X_train = X_train.values
    y_train = y_train.values
    X_test = X_test.values
    y_test = y_test.values

    if use_engineered_features:
        from feature_engineering import engineer_features
        X_train = engineer_features(X_train)
        X_test = engineer_features(X_test) 

    # Train model
    model = SGDLinearRegression(learning_rate=0.01)
    model.fit(X_train, y_train)

    #############Your CODE ENDS HERE##############

    plot_linear_trajectory(model, use_engineered_features=use_engineered_features)