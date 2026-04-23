import numpy as np
from helpers.metrics import compute_mse, compute_position_error, compute_rotation_error
from datasets import prepare_dataset
from visualizer import plot_linear_trajectory


class AnalyticalLinearRegression:
    """Linear regression using closed-form analytical solution.

    Methods:
        fit(X, y): Compute weights using normal equation
        predict(X): Make predictions using learned weights

    Example:
        >>> model = AnalyticalLinearRegression()
        >>> success = model.fit(X_train, y_train)
        >>> if success:
        >>>     y_pred = model.predict(X_test)
    """

    def fit(self, X, y):
        """Compute weights using normal equation.

        Args:
            X (np.ndarray): Training features of shape (n_samples, n_features)
            y (np.ndarray): Target values of shape (n_samples, n_outputs)

        Returns:
            bool: True if successful, False if matrix is singular
        
        
        Implements the analytical least-squares solution using the
        Moore-Penrose pseudoinverse:
            W = pinv(Xb) @ y
        which is numerically equivalent to (Xb^T Xb)^{-1} Xb^T y but
        more stable (handles rank-deficient cases without explicitly
        inverting X^T X).

        Feature map: φ(x) = [1, x1, x2, ..., xd]^T (bias prepended).
        """
        # Add bias column to match φ(x) = [1, x1, ..., xd]
        Xb = np.hstack([np.ones((X.shape[0], 1)), X])  # shape (n, d+1)

        try:
            self.W = np.linalg.pinv(Xb) @ y
        except np.linalg.LinAlgError:
            self.W = None
            return False

        return True

        
        #pass

    def predict(self, X):
        """Make predictions for given input features.

        Args:
            X (np.ndarray): Input features of shape (n_samples, n_features)

        Returns:
            np.ndarray: Predicted values of shape (n_samples, n_outputs)
            
        
        Predict using the same feature map φ(x) = [1, x1, ..., xd].
        """
        if self.W is None:
            raise ValueError("Model not fitted yet. Call fit(X, y) first.")

        Xb = np.hstack([np.ones((X.shape[0], 1)), X])
        return Xb @ self.W
        #pass


if __name__ == "__main__":

    #############Your CODE STARTS HERE##############
    use_engineered_features = False 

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
    model = AnalyticalLinearRegression()
    model.fit(X_train, y_train)

    #############Your CODE ENDS HERE##############

    plot_linear_trajectory(model, use_engineered_features=use_engineered_features)