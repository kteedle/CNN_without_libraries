# framework/module_utils.py
import struct
from framework.tensor import Tensor

def save_model(model, path: str):
    params = model.parameters()

    with open(path, "wb") as f:
        f.write(struct.pack("i", len(params)))

        for p in params:
            shape = p.shape
            f.write(struct.pack("i", len(shape)))
            for dim in shape:
                f.write(struct.pack("i", dim))

            f.write(struct.pack("i", p.size))
            for v in p._flat:
                f.write(struct.pack("f", float(v)))

    print(f"✅ Model saved to {path}")


def load_model(model, path: str):
    params = model.parameters()

    with open(path, "rb") as f:
        n_params = struct.unpack("i", f.read(4))[0]

        if n_params != len(params):
            raise ValueError(f"Model expects {len(params)} params but file has {n_params}")

        for p in params:
            ndim = struct.unpack("i", f.read(4))[0]
            shape = []
            for _ in range(ndim):
                shape.append(struct.unpack("i", f.read(4))[0])

            size = struct.unpack("i", f.read(4))[0]

            if tuple(shape) != p.shape:
                raise ValueError(f"Shape mismatch. File: {shape}, Model: {p.shape}")

            data = []
            for _ in range(size):
                data.append(struct.unpack("f", f.read(4))[0])

            p._flat = data

    print(f"✅ Model loaded from {path}")
