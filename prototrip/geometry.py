import numpy as np

def angle(a, b, c):
    """Angle ABC in degrees. Points are 2D or 3D NumPy arrays."""
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-9:
        return float("nan")
    cosine = np.dot(ba, bc) / denom
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

def inclination_from_vertical(hip, shoulder):
    """Absolute trunk inclination from vertical: 0° upright, 90° horizontal."""
    v = np.asarray(shoulder, dtype=float) - np.asarray(hip, dtype=float)
    norm = np.linalg.norm(v)
    if norm < 1e-9:
        return float("nan")
    vertical = np.array([0.0, -1.0]) if len(v) == 2 else np.array([0.0, -1.0, 0.0])
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(v, vertical)) / norm, -1, 1))))
