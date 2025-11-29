import random

random.seed(5000)

import tensorflow as tf
print("TensorFlow version:", tf.__version__)

from tensorflow.keras import datasets
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras import Model

import matplotlib.pyplot as plt

file = open("100EpochSwapped2DropoutLightAug.txt", "w")

class MyModel(Model):
  def __init__(self):
    super().__init__()
    self.conv1 = Conv2D(32, (3, 3), activation='relu')
    self.conv2 = Conv2D(64, (3, 3), activation='relu')
    self.conv3 = Conv2D(64, (3, 3), activation='relu')
    self.pool1 = MaxPooling2D((2, 2))
    self.pool2 = MaxPooling2D((2, 2))
    self.flatten = Flatten()
    self.d1 = Dense(64, activation='relu')
    self.d2 = Dense(10, activation = 'softmax')
    self.dropout2 = Dropout(0.5)
    self.dropout = Dropout(0.25)

  def call(self, x):
    x = self.conv1(x)
    x = self.conv2(x)
    x = self.pool1(x)
    x = self.dropout(x)
    x = self.conv3(x)
    x = self.pool2(x)
    x = self.flatten(x)
    x = self.d1(x)
    x = self.dropout2(x)
    return self.d2(x)


def main():
    (train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

    # Normalize pixel values (0-1)
    train_images, test_images = train_images / 255.0, test_images / 255.0

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        # tf.keras.layers.RandomRotation(0.1),
        # tf.keras.layers.RandomZoom(0.1),
    ])
    # Add batch sizes
    train_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels)).shuffle(10000).batch(32)

    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels)).batch(32)

    # Create an instance of the model
    model = MyModel()

    loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)

    optimizer = tf.keras.optimizers.Adam()

    train_loss = tf.keras.metrics.Mean(name='train_loss')
    train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')

    test_loss = tf.keras.metrics.Mean(name='test_loss')
    test_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='test_accuracy')

    train_acc_history = []
    test_acc_history = []
    train_loss_history = []
    test_loss_history = []

    @tf.function
    def train_step(images, labels):
        images = data_augmentation(images, training=True)
        with tf.GradientTape() as tape:
            # training=True is only needed if there are layers with different
            # behavior during training versus inference (e.g. Dropout).
            predictions = model(images, training=True)
            loss = loss_object(labels, predictions)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        train_loss(loss)
        train_accuracy(labels, predictions)

    @tf.function
    def test_step(images, labels):
        # training=False is only needed if there are layers with different
        # behavior during training versus inference (e.g. Dropout).
        predictions = model(images, training=False)
        t_loss = loss_object(labels, predictions)

        test_loss(t_loss)
        test_accuracy(labels, predictions)
    
    EPOCHS = 100

    for epoch in range(EPOCHS):
        # Reset the metrics at the start of the next epoch
        train_loss.reset_state()
        train_accuracy.reset_state()
        test_loss.reset_state()
        test_accuracy.reset_state()

        for images, labels in train_ds:
            train_step(images, labels)

        for test_images, test_labels in test_ds:
            test_step(test_images, test_labels)

        file.write(
            f'Epoch {epoch + 1}, '
            f'Loss: {train_loss.result():0.2f}, '
            f'Accuracy: {train_accuracy.result() * 100:0.2f}, '
            f'Test Loss: {test_loss.result():0.2f}, '
            f'Test Accuracy: {test_accuracy.result() * 100:0.2f}\n'
        )

        train_acc_history.append(train_accuracy.result().numpy())
        test_acc_history.append(test_accuracy.result().numpy())
        train_loss_history.append(train_loss.result().numpy())
        test_loss_history.append(test_loss.result().numpy())

    # Plot accuracy
    plt.plot(train_acc_history, label='Train Accuracy')
    plt.plot(test_acc_history, label='Test Accuracy')
    plt.title("Accuracy Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.show()

    # Plot loss
    plt.plot(train_loss_history, label='Train Loss')
    plt.plot(test_loss_history, label='Test Loss')
    plt.title("Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.show()
main()