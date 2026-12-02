
import os
import json
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="MarineVAE")
class Sampling(tf.keras.layers.Layer):

    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class MarineImageGenerator:

    def __init__(self, base_path="/content/drive/MyDrive/ese_genai"):

        self.base_path = base_path

        with open(os.path.join(base_path, "classes.json"), "r") as f:
            self.classes = json.load(f)

        self.num_classes = len(self.classes)

        self.cgan = tf.keras.models.load_model(
            os.path.join(base_path, "cgan_G.keras"),
            compile=False
        )

        self.vae_encoder = tf.keras.models.load_model(
            os.path.join(base_path, "vae_enc.keras"),
            custom_objects={"Sampling": Sampling},
            compile=False
        )

        self.vae_decoder = tf.keras.models.load_model(
            os.path.join(base_path, "vae_dec.keras"),
            compile=False
        )

        print("Marine Image Generator loaded successfully!")
        print("Fish species:", self.num_classes)

    @staticmethod
    def prepare_image(image):
        return np.clip((np.asarray(image) + 1.0) / 2.0, 0.0, 1.0)

    def generate_cgan(self, species, num_images=1, seed=None):

        if species not in self.classes:
            raise ValueError(f"Unknown species. Available: {self.classes}")

        if num_images < 1:
            raise ValueError("num_images must be at least 1")

        class_id = self.classes.index(species)

        rng = np.random.default_rng(seed)

        noise = rng.normal(
            size=(num_images, 100)
        ).astype("float32")

        labels = np.full(
            (num_images, 1),
            class_id,
            dtype=np.int32
        )

        generated = self.cgan(
            [tf.convert_to_tensor(noise),
             tf.convert_to_tensor(labels)],
            training=False
        ).numpy()

        return self.prepare_image(generated)

    def generate_vae(self, num_images=1, seed=None):

        if num_images < 1:
            raise ValueError("num_images must be at least 1")

        rng = np.random.default_rng(seed)

        latent = rng.normal(
            size=(num_images, 64)
        ).astype("float32")

        generated = self.vae_decoder(
            tf.convert_to_tensor(latent),
            training=False
        ).numpy()

        return self.prepare_image(generated)

    def encode_image(self, image):

        image = np.asarray(image, dtype=np.float32)

        if image.shape != (64, 64, 3):
            raise ValueError("Image must have shape (64, 64, 3)")

        image = (image * 2.0) - 1.0

        outputs = self.vae_encoder(
            tf.convert_to_tensor(image[None, ...]),
            training=False
        )

        z_mean, z_log_var, z_sample = outputs

        return {
            "mean": z_mean.numpy(),
            "log_variance": z_log_var.numpy(),
            "sample": z_sample.numpy()
        }
