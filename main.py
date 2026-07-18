import struct
import numpy as np
from numpy._core.numerictypes import float32, uint8

def read_idx_image_file(path: str) -> np.ndarray:
    header_picker = struct.Struct('>IIII')
    with open(path, "rb") as file:
        header: tuple[int, int, int, int] = header_picker.unpack(file.read(16))
        _, count, rows, columns = header

        images = np.frombuffer(file.read(count * rows *  columns), uint8).astype(float32) / 255.0
        return images.reshape(count, rows *  columns)

def read_idx_label_file(path: str) -> np.ndarray:
    header_picker = struct.Struct('>II')
    with open(path, "rb") as file:
        header: tuple[int, int] = header_picker.unpack(file.read(8))
        _, count, = header
        labels = np.frombuffer(file.read(count), uint8)

        one_hot = np.zeros((count, 10), float32)
        one_hot[np.arange(count), labels] = 1.0
        return one_hot


def main():
    images = read_idx_image_file("dataset/train-images.idx3-ubyte")
    labels = read_idx_label_file("dataset/train-labels.idx1-ubyte")

if __name__ == "__main__":
    main()
