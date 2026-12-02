# image-processing-cuda

## Data Generation

Use `gen_data.py` to create blurred .pgm images from a provided filepath.

## Usage

### Build
```bash
$ make clean && make
```

### Run

```bash
$ ./rl_deconv <input.pgm> <psf_type> <params...>
```

Example:
```bash
$ ./rl_deconv data/nebula_01_blurred_iso_gaus.pgm gaussian_iso 3 2.0
```

Where 3 is the kernel size (3x3) and 2.0 is sigma.
