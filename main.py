import tensorflow as tf
from tensorflow import keras
import sys
from datetime import datetime
import os



class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


# Create filename with current date/time
now = datetime.now()
filename = now.strftime("consolerun_%I%M%p_%b%d.txt").lower()
log_file = open(filename, 'w')

# Redirect output to both console and file
# 2
original_stdout = sys.stdout
sys.stdout = Tee(sys.stdout, log_file)

print(f"Logging to: {filename}")
print(f"Run started at: {now.strftime('%Y-%m-%d %H:%M:%S')}")
print("-" * 50)
print("Loading images...")
# Load the training data
train_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    image_size=(224, 224),
    batch_size=32
)

# Get class info
class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Classes: {class_names}")

# Normalize pixels to 0-1 range
train_dataset = train_dataset.map(lambda x, y: (x / 255.0, y))

print("Building model...")
# Simple CNN
model = keras.Sequential([
    keras.layers.Conv2D(16, 3, activation='relu', input_shape=(224, 224, 3)),
    keras.layers.MaxPooling2D(),
    # *** ADDED: Second convolution layer ***
    keras.layers.Conv2D(32, 3, activation='relu'),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),

    # *** ADDED: Dropout to prevent overfitting ***
    keras.layers.Dropout(0.5),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(num_classes, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training...")
# Train for just a few epochs since you have limited data
model.fit(train_dataset, epochs=5)

print("Done!")

# After training, test on the same data to see predictions
print("\nTesting predictions...")
for images, labels in train_dataset.take(1):
    predictions = model.predict(images)

    for i in range(len(predictions)):
        predicted_class = class_names[tf.argmax(predictions[i])]
        actual_class = class_names[labels[i]]
        confidence = tf.nn.softmax(predictions[i])
        max_confidence = tf.reduce_max(confidence)

        print(f"Image {i + 1}: Predicted={predicted_class} ({max_confidence:.1%}), Actual={actual_class}")




sys.stdout = original_stdout
log_file.close()
print(f"\nOutput saved to: {filename}")