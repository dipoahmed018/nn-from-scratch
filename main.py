import struct

import numpy as np
from numpy._core.numerictypes import float32, uint8
from numpy._typing import NDArray


def read_idx_image_file(path: str) -> NDArray[float32]:
    header_picker = struct.Struct(">IIII")
    with open(path, "rb") as file:
        header: tuple[int, int, int, int] = header_picker.unpack(file.read(16))
        _, count, rows, columns = header

        images = (
            np.frombuffer(file.read(count * rows * columns), uint8).astype(float32)
            / 255.0
        )
        return images.reshape(count, rows * columns)


def read_idx_label_file(path: str) -> NDArray[float32]:
    header_picker = struct.Struct(">II")
    with open(path, "rb") as file:
        header: tuple[int, int] = header_picker.unpack(file.read(8))
        (
            _,
            count,
        ) = header
        labels = np.frombuffer(file.read(count), uint8)

        one_hot = np.zeros((count, 10), float32)
        one_hot[np.arange(count), labels] = 1.0
        return one_hot


def main():
    # input layer
    images = read_idx_image_file("dataset/train-images.idx3-ubyte")
    labels = read_idx_label_file("dataset/train-labels.idx1-ubyte")

    # forward pass
    input_size: int = images.shape[1]
    h1_size: int = 27
    h2_size: int = 18
    o_size: int = 10

    w1 = np.random.randn(input_size, h1_size) * np.sqrt(2 / input_size)
    w2 = np.random.randn(h1_size, h2_size) * np.sqrt(2 / h1_size)
    w3 = np.random.randn(h2_size, o_size) * np.sqrt(2 / h2_size)
    layers = [w1, w2, w3]

    for i, image in enumerate(images):
        # Hidden layer
        z = image
        for layer in layers[:-1]:
            z = z @ layer
            z = np.maximum(0, z)

        # outpt layer and softamx
        z = z @ layers[-1]
        exp_z = np.exp(z)
        probability = exp_z / np.sum(exp_z)

        # Error calculation MSE
        error = labels[i] - probability
        mse = np.mean(error ** 2)


if __name__ == "__main__":
    main()
