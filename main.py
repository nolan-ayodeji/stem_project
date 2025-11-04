import tensorflow as tf
from tensorflow import keras
import sys
from datetime import datetime
import os
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout


# --- Logger Class (Keep as is) ---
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


now = datetime.now()
filename = now.strftime("consolerun_%I%M%p_%b%d_DEEP.txt").lower()
log_file = open(filename, 'w')
original_stdout = sys.stdout
sys.stdout = Tee(sys.stdout, log_file)

print(f"Logging to: {filename}")
print(f"Run started at: {now.strftime('%Y-%m-%d %H:%M:%S')}")
print("-" * 50)
print("Loading images...")

# --- DATA LOADING (Keep as is) ---
train_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    image_size=(224, 224),
    batch_size=32
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Classes: {class_names}")

# Normalize pixels to 0-1 range
train_dataset = train_dataset.map(lambda x, y: (x / 255.0, y))

# --- REVISED MODEL BUILDING ---
print("Building DEEPER model...")
model = keras.Sequential([
    # Block 1 (More filters)
    Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(),

    # Block 2 (Increased depth)
    Conv2D(64, 3, activation='relu'),
    MaxPooling2D(),

    # *** NEW BLOCK 3: Added for deeper feature extraction ***
    Conv2D(128, 3, activation='relu'),
    MaxPooling2D(),

    Flatten(),

    Dropout(0.5),  # Standard Dropout is fine now with large data
    Dense(128, activation='relu'),  # Increased dense layer size for capacity
    Dense(num_classes, activation='softmax')
])

# Compile (Keep as is)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training...")
# Train for 10 epochs now that you have sufficient data
model.fit(train_dataset, epochs=10)

print("Done!")

# --- Testing predictions (Keep as is) ---
print("\nTesting predictions...")
# Predict on the first batch only to see progress
for images, labels in train_dataset.take(1):
    predictions = model.predict(images)
    # ... (prediction loop code) ...
    for i in range(len(predictions)):
        predicted_class = class_names[tf.argmax(predictions[i])]
        actual_class = class_names[labels[i]]
        confidence = tf.nn.softmax(predictions[i])
        max_confidence = tf.reduce_max(confidence)

        print(f"Image {i + 1}: Predicted={predicted_class} ({max_confidence:.1%}), Actual={actual_class}")

sys.stdout = original_stdout
log_file.close()
print(f"\nOutput saved to: {filename}")