"""All algorithms, written with NumPy and loops (no ready-made filters)."""
from collections import deque
import numpy as np

def clip(img):
    return np.clip(img, 0, 255).astype(np.uint8)

def per_channel(img, func, *args):
    """Run a 2D filter on a gray image, or on each channel of an RGB image."""
    if img.ndim == 2:
        return func(img, *args)
    return np.dstack([func(img[:, :, c], *args) for c in range(3)])

def to_gray(img):
    if img.ndim == 2:
        return img
    return clip(np.round(0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]))

# ---------- point operations ----------
def threshold(img, t=128):
    return np.where(to_gray(img) >= t, 255, 0).astype(np.uint8)

def brightness(img, bias=40):
    return clip(img.astype(float) + bias)

def contrast_stretch(img):
    lo, hi = float(img.min()), float(img.max())
    if hi == lo:
        return img.copy()
    return clip((img - lo) * 255.0 / (hi - lo))

def histogram_equalization(img):
    gray = to_gray(img)
    hist = np.zeros(256)
    for value in gray.ravel():
        hist[value] += 1
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0]
    if cdf[-1] == cdf_min:
        return gray.copy()
    lut = clip(np.round((cdf - cdf_min) * 255 / (cdf[-1] - cdf_min)))
    return lut[gray]

def gamma_correction(img, gamma=0.6):
    return clip(255 * (img / 255.0) ** gamma)

# ---------- spatial filters ----------
def neighborhoods(img, size):
    """Yield (row, col, shifted image) for every position in a size x size window."""
    pad = size // 2
    padded = np.pad(img.astype(float), pad, mode="edge")
    h, w = img.shape
    for i in range(size):
        for j in range(size):
            yield i, j, padded[i:i + h, j:j + w]

def convolve(img, kernel):
    """Correlation with a square odd-sized kernel; returns floats."""
    out = np.zeros(img.shape)
    for i, j, shifted in neighborhoods(img, kernel.shape[0]):
        out += kernel[i, j] * shifted
    return out

def average_filter(img, size=3):
    return clip(convolve(img, np.ones((size, size)) / size ** 2))

def median_filter(img, size=3):
    stack = np.stack([s for _, _, s in neighborhoods(img, size)])
    return clip(np.median(stack, axis=0))

def sobel(img):
    gray = to_gray(img)
    gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    return clip(np.hypot(convolve(gray, gx), convolve(gray, gx.T)))

def laplacian(img):
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return clip(np.abs(convolve(to_gray(img), kernel)))

# ---------- frequency filters ----------
def frequency_mask(shape, cutoff, kind):
    h, w = shape
    u, v = np.ogrid[:h, :w]
    d = np.sqrt((u - h // 2) ** 2 + (v - w // 2) ** 2)
    if kind == "ideal":
        return (d <= cutoff).astype(float)
    if kind == "gaussian":
        return np.exp(-d ** 2 / (2 * cutoff ** 2))
    return 1 / (1 + (d / cutoff) ** 4)  # Butterworth, order 2

def apply_fft(channel, cutoff, kind, high):
    """Return the filtered channel as floats. Image is padded to reduce wrap-around."""
    h, w = channel.shape
    padded = np.pad(channel.astype(float), ((0, h), (0, w)), mode="reflect")
    mask = frequency_mask(padded.shape, 2 * cutoff, kind)
    if high:
        mask = 1 - mask
    spectrum = np.fft.fftshift(np.fft.fft2(padded))
    return np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * mask)))[:h, :w]

def low_pass(img, cutoff=40, kind="gaussian"):
    return per_channel(img, lambda c: clip(apply_fft(c, cutoff, kind, False)))

def high_pass(img, cutoff=30, kind="gaussian"):
    return per_channel(img, lambda c: clip(np.abs(apply_fft(c, cutoff, kind, True))))

def butterworth_sharpen(img, cutoff=40, amount=1.0):
    return per_channel(img, lambda c: clip(c + amount * apply_fft(c, cutoff, "butterworth", True)))

# ---------- segmentation ----------
def fill_holes(mask):
    """Flood the background from the border; whatever is not reached is an object."""
    h, w = mask.shape
    outside = np.zeros((h, w), bool)
    border = [(r, c) for r in range(h) for c in (0, w - 1)] + [(r, c) for c in range(w) for r in (0, h - 1)]
    queue = deque()
    for r, c in border:
        if not mask[r, c] and not outside[r, c]:
            outside[r, c] = True
            queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= y < h and 0 <= x < w and not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    return ~outside

def edge_segmentation(img, t=80):
    mask = fill_holes(sobel(img) > t)
    return np.where(mask, 255, 0).astype(np.uint8)

def knn_segmentation(img, k=5):
    """Training pixels: image centre = object, image border = background."""
    rgb = img.astype(float) if img.ndim == 3 else np.dstack([img] * 3).astype(float)
    h, w = rgb.shape[:2]
    rng = np.random.default_rng(0)
    obj = rgb[rng.integers(h * 2 // 5, h * 3 // 5 + 1, 150).clip(0, h - 1),
              rng.integers(w * 2 // 5, w * 3 // 5 + 1, 150).clip(0, w - 1)]
    ys, xs = rng.integers(0, h, 150), rng.integers(0, w, 150)
    ys[:75] = rng.choice([0, h - 1], 75)
    xs[75:] = rng.choice([0, w - 1], 75)
    train = np.vstack([obj, rgb[ys, xs]])
    labels = np.r_[np.ones(150), np.zeros(150)]
    pixels = rgb.reshape(-1, 3)
    result = np.zeros(len(pixels), bool)
    for start in range(0, len(pixels), 5000):
        chunk = pixels[start:start + 5000]
        dist = ((chunk[:, None, :] - train[None]) ** 2).sum(axis=2)
        nearest = np.argpartition(dist, k, axis=1)[:, :k]
        result[start:start + 5000] = labels[nearest].mean(axis=1) > 0.5
    out = img.copy()
    out[~result.reshape(h, w)] = 0
    return out

# ---------- noise (for testing) ----------
def add_salt_pepper(img, amount=0.05):
    out = img.copy()
    r = np.random.default_rng(1).random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out
