# Digital Image Processing with NumPy

A coursework project exploring fundamental digital image processing techniques, with core operations implemented using NumPy.

## Overview

The notebook applies the following techniques to the sample photograph:

- RGB channel decomposition and grayscale conversion
- Intensity-profile visualization
- 2D convolution and boundary handling (`reflect`, `edge`, `constant`)
- Thresholding, median, Gaussian, and box filters
- Laplacian response and Sobel gradient visualization
- 2D Fourier transform and log-magnitude spectrum
- Ideal circular low-pass and high-pass filtering
- Image enlargement through zero-padding in the Fourier domain

## Example results

### Input photograph and RGB channels

![RGB channels](results/rgb_channels.png)

### Grayscale conversion and intensity profile

![Grayscale and intensity profile](results/grayscale_and_intensity_profile.png)

### Spatial-domain filtering

![Spatial filtering overview](results/spatial_filters_overview.png)

### Laplacian edge response

![Laplacian response](results/laplacian_response.png)

### Frequency-domain processing

![Fourier spectrum and frequency filters](results/frequency_domain.png)

### Fourier-domain enlargement

![Fourier zoom result](results/fourier_zoom.png)

## Project structure

```text
 digital-image-processing/
 ├── data/
 │   └── sample_image.png
 ├── notebooks/
 │   └── image_processing_demo.ipynb
 ├── results/
 │   ├── rgb_channels.png
 │   ├── grayscale_and_intensity_profile.png
 │   ├── spatial_filters_overview.png
 │   ├── laplacian_response.png
 │   ├── frequency_domain.png
 │   └── fourier_zoom.png
 ├── src/
 │   ├── __init__.py
 │   └── image_processing.py
 ├── tests/
 │   └── test_image_processing.py
 ├── .gitignore
 ├── README.md
 └── requirements.txt
```

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Run the notebook

Open the `digital-image-processing` folder in VS Code, open `notebooks/image_processing_demo.ipynb`, select the Python environment where the requirements are installed, and choose **Run All**.

The notebook searches the current folder and its parents for `src/image_processing.py`, so it works when launched from the project root or its `notebooks/` folder.

You can replace `data/sample_image.png` with another RGB image using the same filename and rerun all cells. The figures in `results/` will be regenerated.

## Run tests

```bash
pytest -q
```

## Implementation notes

- Core image-processing operations are implemented with NumPy.
- Matplotlib is used for visualization and Pillow is used to load the sample image.
- The convolution implementation uses explicit loops for clarity and educational value; it is not optimized for large images.
- Convolution returns floating-point values so signed derivative responses are not lost before visualization.
- Median-filter kernel sizes must be positive odd integers.
- Fourier-domain filtering uses ideal circular masks. Sharp frequency cutoffs can produce ringing artifacts.
- Fourier zero-padding provides band-limited periodic interpolation; it is not a learned super-resolution method.

## Image attribution

The current sample photograph was supplied for this project. Confirm that you have permission to redistribute it before making the repository public.

## Academic context

This repository is an organized and reproducible presentation of an image-processing coursework assignment. The code is structured for readability and testing; implementation details may differ from the original exploratory coursework notebook where correctness and reproducibility required fixes.
