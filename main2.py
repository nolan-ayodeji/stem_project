import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
from datetime import datetime

#!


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


# Setup logging
now = datetime.now()
filename = now.strftime("consolerun_%I%M%p_%b%d.txt").lower()
log_file = open(filename, 'w')
original_stdout = sys.stdout
sys.stdout = Tee(sys.stdout, log_file)

print(f"Logging to: {filename}")
print(f"Run started at: {now.strftime('%Y-%m-%d %H:%M:%S')}")
print("-" * 50)

# Load with validation split (80/20)
print("Loading images...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    'train',
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Classes: {class_names}")
print(f"Number of classes: {num_classes}")

# Data augmentation
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


# Normalize and augment
def prepare_dataset(ds, augment=False):
    ds = ds.map(lambda x, y: (x / 255.0, y))
    if augment:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y))
    return ds.prefetch(buffer_size=tf.data.AUTOTUNE)


train_dataset = prepare_dataset(train_dataset, augment=True)
val_dataset = prepare_dataset(val_dataset)

# Better model architecture
print("Building model...")
model = keras.Sequential([
    keras.layers.Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
    keras.layers.MaxPooling2D(),

    keras.layers.Conv2D(64, 3, activation='relu'),
    keras.layers.MaxPooling2D(),

    keras.layers.Conv2D(128, 3, activation='relu'),
    keras.layers.MaxPooling2D(),

    keras.layers.Conv2D(128, 3, activation='relu'),
    keras.layers.MaxPooling2D(),

    keras.layers.Flatten(),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'best_model.keras',
        save_best_only=True,
        monitor='val_accuracy'
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3
    )
]

print("Training...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=30,  # Will stop early if needed
    callbacks=callbacks
)

print("\nFinal Results:")
print(f"Best validation accuracy: {max(history.history['val_accuracy']):.2%}")

# Evaluate on validation set
val_loss, val_acc = model.evaluate(val_dataset)
print(f"Validation accuracy: {val_acc:.2%}")

sys.stdout = original_stdout
log_file.close()
print(f"\nOutput saved to: {filename}")