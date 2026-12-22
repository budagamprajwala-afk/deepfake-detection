import os, kagglehub, tensorflow as tf
from tensorflow.keras import layers

path = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
base = os.path.join(path, "real_vs_fake", "real-vs-fake")

def load(split, batches):
    ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(base, split), image_size=(224, 224),
        batch_size=32, label_mode="binary", seed=42)   # fake=0, real=1
    ds = ds.take(batches)
    return ds.map(lambda x, y: (x / 255.0, y)).prefetch(tf.data.AUTOTUNE)

train_ds = load("train", 300)   # ~9600 images
val_ds = load("valid", 60)

backbone = tf.keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(224, 224, 3))
backbone.trainable = False

inputs = tf.keras.Input((224, 224, 3))
x = layers.Rescaling(255.0)(inputs)
x = backbone(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=5)

# fine-tuning
backbone.trainable = True
for layer in backbone.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=3)

model.save("deepfake_model.keras")


# Testing
test_ds = load("test", 60)
loss, acc = model.evaluate(test_ds)
print(f"Test accuracy: {acc*100:.2f}%")
