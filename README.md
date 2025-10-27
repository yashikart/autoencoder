# autoencoder

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import matplotlib.pyplot as plt

# Load MNIST data
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.reshape(-1, 784) / 255.0
x_test = x_test.reshape(-1, 784) / 255.0

# Build simple autoencoder
inp = Input(shape=(784,))
enc = Dense(32, activation='relu')(inp)
dec = Dense(784, activation='sigmoid')(enc)
autoencoder = Model(inp, dec)
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# Train it
autoencoder.fit(x_train, x_train, epochs=5, batch_size=256, shuffle=True)

# Test reconstruction
decoded = autoencoder.predict(x_test)

# Show original vs reconstructed
for i in range(5):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
    plt.subplot(2, 5, i + 6)
    plt.imshow(decoded[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
plt.show()
