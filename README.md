# Simulated CT Topogram From Tomogram Slices

This project generates simulated CT Topogram / Scout / Localizer images from an already reconstructed CT tomogram DICOM slice series.

Important distinction: a real CT topogram is acquired by the scanner as a low-dose projection image before or during scan planning. This program does not reconstruct scanner raw data. It performs post-processing on a reconstructed 3D CT volume and creates a digitally reconstructed radiograph (DRR-like) projection.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If your DICOM files use compressed transfer syntaxes, you may also need a pydicom pixel decoder such as `pylibjpeg`.

## Input

The input is a folder containing one CT DICOM series sorted along the patient z direction, or at least sortable using DICOM metadata. The program reads and uses:

- `PixelSpacing`
- `SliceThickness`
- `ImagePositionPatient`
- `ImageOrientationPatient`
- `RescaleSlope`
- `RescaleIntercept`

Stored CT pixel values are converted to HU before projection.

## Basic Usage

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_AP.png \
  --view AP \
  --method attenuation
```

Also write a DICOM Secondary Capture:

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_AP.png \
  --output-dicom ./topogram_AP.dcm \
  --view AP \
  --method attenuation
```

The PNG output is an 8-bit display image. The DICOM output preserves the
projection values as 16-bit pixels with `RescaleSlope` and `RescaleIntercept`.
Use `--method mean` or `--method mip` when you want DICOM pixel measurements in
CT-derived HU. The `attenuation` method stores line-integral attenuation values,
not HU.

Generate a lateral topogram:

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_lateral.png \
  --view left-lateral \
  --method attenuation
```

Use mean projection or MIP:

```bash
python reconstruct_topogram.py --input ./dicom_folder --output mean_AP.png --view AP --method mean
python reconstruct_topogram.py --input ./dicom_folder --output mip_AP.png --view AP --method mip
```

Use an arbitrary axial-plane projection angle:

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_35deg.png \
  --view angle \
  --angle-deg 35 \
  --method attenuation
```

Resample before projection:

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_iso.png \
  --view AP \
  --method attenuation \
  --isotropic
```

or:

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_spacing.png \
  --spacing 1,1,1
```

Window and invert final grayscale:

```bash
python reconstruct_topogram.py \
  --input ./dicom_folder \
  --output ./topogram_windowed.png \
  --window-width 2000 \
  --window-level 300 \
  --invert
```

## Projection Views

Supported views:

- `AP`
- `PA`
- `left-lateral`
- `right-lateral`
- `lateral`, an alias for `left-lateral`
- `angle` with `--angle-deg`

The code uses the DICOM LPS patient coordinate system. Output rows are oriented superior-to-inferior. AP and PA output columns are oriented so image right corresponds to patient left, which follows common frontal radiograph display convention.

## Projection Methods

### Mean projection

Computes the average HU along the projection axis.

### MIP

Computes the maximum HU along the projection axis. This emphasizes bone, contrast, and dense structures.

### Attenuation projection

Approximates a DRR-like X-ray line integral:

```text
mu = mu_water * (HU / 1000 + 1)
projection = sum(mu * ray_step_mm)
```

Values below air are clipped so attenuation does not become negative. This is a simplified monochromatic approximation and does not model scanner spectrum, bowtie filtration, scatter, detector response, or true acquisition geometry.

## Code Structure

The main script exposes the requested modular functions:

- `load_dicom_series()`
- `convert_to_hu()`
- `resample_volume()`
- `generate_projection()`
- `postprocess_topogram()`
- `save_output()`

## Synthetic Test

Run the included phantom test:

```bash
python test_synthetic_phantom.py
```

It creates a simple 3D phantom with soft-tissue and dense structures, verifies AP and lateral output geometry, and writes preview images to:

```text
synthetic_test_outputs/
```

## Notes And Limitations

- This is a simulated topogram from reconstructed CT slices, not a real scanner topogram.
- Slice spacing is checked using `ImagePositionPatient`; non-uniform spacing produces a warning.
- Strongly oblique acquisitions may need prior resampling to a patient-aligned grid.
- `angle` projection is intended for axial-plane oblique views. For best geometric accuracy, resample to isotropic spacing first.
- DICOM Secondary Capture output is suitable for review and interchange, but it is still a derived image.
