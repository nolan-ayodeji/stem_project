import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping  # NEW: Import for Early Stopping
import sys
from datetime import datetime
import os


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
filename = now.strftime("consolerun_%I%M%p_%b%d_AGGRO_AUG.txt").lower()
log_file = open(filename, 'w')
original_stdout = sys.stdout
sys.stdout = Tee(sys.stdout, log_file)
print(f"Logging to: {filename}")
print(f"Run started at: {now.strftime('%Y-%m-%d %H:%M:%S')}")
print("-" * 50)

# --- Load and Split Data (Keep as is) ---
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 4
VALIDATION_SPLIT = 0.2

print("Loading and splitting images...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    subset='training',
    validation_split=VALIDATION_SPLIT,
    seed=123
)
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    subset='validation',
    validation_split=VALIDATION_SPLIT,
    seed=123
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Classes: {class_names}")

# --- REVISED: AGGRESSIVE Data Augmentation Layer ---
print("Applying AGGRESSIVE Data Augmentation...")
data_augmentation = keras.Sequential(
    [
        keras.layers.RandomFlip("horizontal_and_vertical"),  # Increased variance
        keras.layers.RandomRotation(0.4),  # Up to 40% rotation (was 20%)
        keras.layers.RandomZoom(0.3),  # Up to 30% zoom (was 20%)
        keras.layers.RandomTranslation(0.2, 0.2, fill_mode='nearest'),  # Increased shifting
        keras.layers.RandomContrast(0.3)  # NEW: Random contrast change
    ]
)


def preprocess_data(image, label):
    image = image / 255.0
    return data_augmentation(image, training=True), label


train_dataset = train_dataset.map(preprocess_data)
validation_dataset = validation_dataset.map(lambda x, y: (x / 255.0, y))

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(100).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# --- Building the Model (Increased Dropout) ---
print("Building model...")
model = Sequential([
    Conv2D(32, 3, activation='relu', input_shape=IMAGE_SIZE + (3,)),
    MaxPooling2D(),
    Conv2D(64, 3, activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dropout(0.7),  # INCREASED DROPOUT to 70% to strongly combat overfitting (was 50%)
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# --- REVISED: Training with Early Stopping ---
print("Training...")

# Define Early Stopping callback
early_stopping = EarlyStopping(
    monitor='val_loss',  # Metric to watch (validation loss)
    patience=8,  # Number of epochs to wait for improvement (was 8)
    min_delta=0.001,  # Minimum required change to qualify as improvement
    restore_best_weights=True  # Keep the weights from the best epoch
)

# Train with a high max epoch count (100), letting EarlyStopping finish the job
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=100,  # Max possible epochs
    callbacks=[early_stopping]  # Apply the early stopping rule
)
print(f"Done! (Training finished after {len(history.history['loss'])} epochs)")

# --- Testing predictions on ALL 13 Images (Keep as is) ---
print("\nTesting predictions on ALL 13 Images...")

test_all_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    image_size=IMAGE_SIZE,
    batch_size=1,
    shuffle=False,
)

test_all_dataset = test_all_dataset.map(lambda x, y: (x / 255.0, y))

correct_predictions = 0
total_predictions = 0
image_counter = 0

for images, labels in test_all_dataset:
    predictions = model.predict(images, verbose=0)

    predicted_class = class_names[tf.argmax(predictions[0])]
    actual_class = class_names[labels[0]]
    confidence = tf.nn.softmax(predictions[0])
    max_confidence = tf.reduce_max(confidence)

    is_correct = predicted_class == actual_class
    if is_correct:
        correct_predictions += 1
    total_predictions += 1
    image_counter += 1

    print(
        f"Image {image_counter:02d}: Predicted={predicted_class} ({max_confidence:.1%}), Actual={actual_class} -> {'CORRECT' if is_correct else 'INCORRECT'}")

if total_predictions > 0:
    print("-" * 50)
    print(
        f"Overall Accuracy (): {correct_predictions / total_predictions:.2%} ({correct_predictions}/{total_predictions})")
else:
    print("Could not run final test.")

sys.stdout = original_stdout
log_file.close()
print(f"\nOutput saved to: {filename}")