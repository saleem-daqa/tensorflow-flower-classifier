#!/usr/bin/env python3
"""
Command-line inference for the flower image classifier.

Loads a saved Keras model and a JSON category map, runs prediction on an image,
and prints the top K classes with human-readable names and probabilities.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image

IMG_SIZE = 224


def process_image(image: np.ndarray) -> np.ndarray:
    """Resize to 224x224, scale to [0, 1], return a NumPy array (224, 224, 3)."""
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    return image.numpy()


def predict(image_path: str, model: tf.keras.Model, top_k: int = 5) -> tuple[np.ndarray, list[str]]:
    """Load image from disk, run the model, return top-k probabilities and class index strings."""
    image = Image.open(image_path).convert("RGB")
    image = np.asarray(image)
    processed_image = process_image(image)
    processed_image = np.expand_dims(processed_image, axis=0)

    num_classes = int(model.output_shape[-1])
    k = min(max(1, top_k), num_classes)

    predictions = model.predict(processed_image, verbose=0)
    probabilities, class_indices = tf.math.top_k(predictions[0], k=k)

    probs = probabilities.numpy()
    classes = [str(int(class_id)) for class_id in class_indices.numpy()]
    return probs, classes


def load_category_names(path: str) -> dict[str, str]:
    """Load JSON mapping class index strings (e.g. '0') to display names."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("category_names JSON must be an object mapping class id strings to names.")
    return {str(k): str(v) for k, v in data.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict flower class from an image using a trained Keras model."
    )
    parser.add_argument("image_path", help="Path to the input image file")
    parser.add_argument("checkpoint", help="Path to the saved Keras model (e.g. flower_classifier.h5)")
    parser.add_argument(
        "--category_names",
        default="label_map.json",
        help="JSON file mapping class index strings to human-readable names (default: label_map.json)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        metavar="K",
        help="Number of most likely classes to print (default: 5)",
    )
    args = parser.parse_args(argv)

    if not os.path.isfile(args.image_path):
        print(f"Error: image not found: {args.image_path}", file=sys.stderr)
        return 1
    if not os.path.isfile(args.checkpoint):
        print(f"Error: model checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1
    if not os.path.isfile(args.category_names):
        print(f"Error: category names file not found: {args.category_names}", file=sys.stderr)
        return 1

    category_map = load_category_names(args.category_names)
    model = tf.keras.models.load_model(
        args.checkpoint,
        custom_objects={"KerasLayer": hub.KerasLayer},
        compile=False,
    )

    probs, classes = predict(args.image_path, model, top_k=args.top_k)

    print(f"Image: {args.image_path}")
    print(f"Model: {args.checkpoint}")
    print(f"Top {len(probs)} classes:\n")

    for rank, (prob, class_id) in enumerate(zip(probs, classes), start=1):
        name = category_map.get(class_id, f"(unknown label {class_id})")
        print(f"  {rank}. {name}")
        print(f"     class id: {class_id}, probability: {float(prob):.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
