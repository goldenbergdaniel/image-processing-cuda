import argparse
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image
from scipy import signal


def gaussian_blur_iso(size: int, sigma: float) -> np.ndarray:
    if size <= 0 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    if sigma <= 0.0:
        raise ValueError("Sigma must be positive")

    x = np.arange(-(size // 2), (size // 2) + 1, dtype=np.float32)
    xx, yy = np.meshgrid(x, x)
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    psf /= np.sum(psf)

    return psf


def read_image(img_path: str) -> np.ndarray:
    print(f"[LOG] Reading image from: {img_path}")

    with Image.open(img_path) as raw_img:
        orig_format = raw_img.format
        img = raw_img.convert("L")

    print(f"[LOG] Loaded image: format={orig_format}, size={img.size}, mode={img.mode}")

    if img.size[0] < 64 or img.size[1] < 64:
        raise ValueError(f"Image must be at least 64x64 pixels (got {img.size})")

    return np.array(img, dtype=np.float32)


def save_psf(path: Path, psf: np.ndarray) -> None:
    if psf.ndim != 2:
        raise ValueError(f"PSF must be 2D (got shape {psf.shape})")
    kh, kw = psf.shape
    np.savetxt(path, psf, fmt="%.9g", header=f"{kw} {kh}", comments="")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gen_data.py",
        description="Generate blurred PGM data for the CUDA image processor.",
    )
    parser.add_argument("filename", help="Input image path")
    parser.add_argument("-o", "--out-dir", default="data", help="Output directory")
    parser.add_argument("--kernel-size", type=int, default=15, help="Odd PSF kernel size")
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian sigma")
    parser.add_argument("--add-noise", action="store_true", help="Add Poisson background noise")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = parser.parse_args()

    img = read_image(args.filename)
    psf = gaussian_blur_iso(args.kernel_size, args.sigma)

    print(f"[LOG] Convolving image {img.shape} with PSF {psf.shape}")
    blurred = signal.convolve2d(img, psf, mode="same", boundary="symm")

    if args.add_noise:
        rng = np.random.default_rng(args.seed)
        blurred = rng.poisson(np.clip(blurred, 0, None)).astype(np.float32)

    out_arr = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_arr, mode="L")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = PureWindowsPath(args.filename).stem
    out_path = out_dir / f"{stem}_blurred_iso_gaus.pgm"
    psf_path = out_dir / f"{stem}_blurred_iso_gaus.psf"

    print(f"[LOG] Saving image to: {out_path}")
    out_img.save(out_path)

    print(f"[LOG] Saving PSF to: {psf_path}")
    save_psf(psf_path, psf)

    print("[LOG] Image and PSF saved successfully")


if __name__ == "__main__":
    main()
