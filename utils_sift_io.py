import numpy as np
import struct

def read_fvecs(file_path):
    a = np.fromfile(file_path, dtype=np.float32)
    d = a.view(np.int32)[0]
    return a.reshape(-1, d + 1)[:, 1:]

def write_fbin(path, X):
    n, d = X.shape
    X = np.ascontiguousarray(X.astype(np.float32))
    with open(path, "wb") as f:
        f.write(struct.pack("i", n))
        f.write(struct.pack("i", d))
        X.tofile(f)