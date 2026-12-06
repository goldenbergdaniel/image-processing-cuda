# image-processing-cuda

## Data Generation

```bash
$ python gen_data.py path/to/input.jpg -o <output_dir> --kernel-size <size> --sigma <sigma> --seed <seed>
```

This will produce a blurred .pgm file and the psf used to create it as a text (.psf) file.
Optionally, Poisson noise can be added using `--add-noise`.

### Environment Creation

With conda: 

```bash
$ conda create -n myenv python scipy pillow 
```

Or, with pip:

```bash
$ python -m venv /path/to/venv
$ source /path/to/venv/bin/activate
$ pip install scipy pillow
```

## Usage

### Build
```bash
$ make clean && make
```

### Run

```bash
$ ./rl_deconv <input.pgm> <kernel.psf>
```

Example:
```bash
$ ./rl_deconv data/nebula_01_blurred_iso_gaus.pgm data/nebula_01_blurred_iso_gaus.psf
```

Optionally, specify the number of iterations with `--num-iters`
