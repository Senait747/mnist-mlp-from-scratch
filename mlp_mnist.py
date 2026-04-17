# Create the main Python file (this is NOT running Python, it's creating a file)
cat > mlp_mnist.py << 'EOF'
import numpy as np
from tensorflow.keras.datasets import mnist

class MLPFromScratch:
    def __init__(self, input_size=784, hidden_size=128, output_size=10, learning_rate=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.lr = learning_rate
        
        # Initialize weights
        self.w1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def cross_entropy_loss(self, predictions, targets):
        epsilon = 1e-15
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        return -np.sum(targets * np.log(predictions)) / predictions.shape[0]
    
    def forward(self, X):
        self.z1 = np.dot(X, self.w1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.w2) + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2
    
    def backward(self, X, y_true, y_pred):
        batch_size = X.shape[0]
        
        # Output layer gradients
        dz2 = y_pred - y_true
        self.dw2 = np.dot(self.a1.T, dz2) / batch_size
        self.db2 = np.sum(dz2, axis=0, keepdims=True) / batch_size
        
        # Hidden layer gradients
        da1 = np.dot(dz2, self.w2.T)
        dz1 = da1 * (self.a1 * (1 - self.a1))
        self.dw1 = np.dot(X.T, dz1) / batch_size
        self.db1 = np.sum(dz1, axis=0, keepdims=True) / batch_size
    
    def update_parameters(self):
        self.w1 -= self.lr * self.dw1
        self.b1 -= self.lr * self.db1
        self.w2 -= self.lr * self.dw2
        self.b2 -= self.lr * self.db2
    
    def train_batch(self, X_batch, y_batch):
        # One-hot encode labels
        y_one_hot = np.zeros((y_batch.shape[0], self.output_size))
        y_one_hot[np.arange(y_batch.shape[0]), y_batch] = 1
        
        # Forward pass
        predictions = self.forward(X_batch)
        
        # Compute loss
        loss = self.cross_entropy_loss(predictions, y_one_hot)
        
        # Backward pass
        self.backward(X_batch, y_one_hot, predictions)
        
        # Update parameters
        self.update_parameters()
        
        return loss
    
    def predict(self, X):
        probabilities = self.forward(X)
        return np.argmax(probabilities, axis=1)
    
    def accuracy(self, X, y):
        predictions = self.predict(X)
        return np.mean(predictions == y) * 100

def load_and_preprocess_mnist():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)
    return (X_train, y_train), (X_test, y_test)

def main():
    print("Loading MNIST data...")
    (X_train, y_train), (X_test, y_test) = load_and_preprocess_mnist()
    
    print("Initializing MLP model...")
    model = MLPFromScratch(input_size=784, hidden_size=128, output_size=10, learning_rate=0.01)
    
    print("Training model for 30 epochs...")
    epochs = 30
    batch_size = 128
    n_batches = X_train.shape[0] // batch_size
    
    for epoch in range(epochs):
        # Shuffle data
        indices = np.random.permutation(X_train.shape[0])
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        
        epoch_loss = 0
        for i in range(n_batches):
            start = i * batch_size
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            
            loss = model.train_batch(X_batch, y_batch)
            epoch_loss += loss
        
        avg_loss = epoch_loss / n_batches
        test_acc = model.accuracy(X_test, y_test)
        
        print(f"Epoch {epoch+1:2d}/{epochs} | Loss: {avg_loss:.6f} | Test Accuracy: {test_acc:.2f}%")
    
    print(f"\nFinal Test Accuracy: {model.accuracy(X_test, y_test):.2f}%")

if __name__ == "__main__":
    main()
EOF