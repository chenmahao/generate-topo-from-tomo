#!/usr/bin/env python3
"""
Generate simulated CT topogram / scout / localizer images from reconstructed
CT tomogram DICOM slices.

This is a post-processing DRR-like projection from an existing 3D CT volume,
not scanner raw-data topogram reconstruction.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


LPS_LEFT = np.array([1.0, 0.0, 0.0], dtype=np.float64)
LPS_POSTERIOR = np.array([0.0, 1.0, 0.0], dtype=np.float64)
LPS_SUPERIOR = np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass
class CTVolume:
    """A CT volume in array order (slice, row, column)."""

    data: np.ndarray
    spacing: Tuple[float, float, float]
    axis_directions: np.ndarray
    origin: np.ndarray
    datasets: list
    warnings: list[str]


@dataclass
class ProjectionResult:
    image: np.ndarray
    spacing: Tuple[float, float]
    view: str
    method: str
    row_direction: np.ndarray
    column_direction: np.ndarray


def _normalize(vector: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Encountered a zero-length direction vector in metadata.")
    return arr / norm


def _require_pydicom():
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError(
            "pydicom is required for DICOM input/output. Install with: pip install pydicom"
        ) from exc
    return pydicom


def _iter_files(folder: Path) -> Iterable[Path]:
    for root, _, files in os.walk(folder):
        for name in files:
            if name.startswith("."):
                continue
            yield Path(root) / name


def load_dicom_series(input_folder: str | Path) -> CTVolume:
    """
    Read a folder of CT DICOM slices, sort them along the DICOM slice normal,
    and return raw pixel values plus geometry.

    Uses PixelSpacing, SliceThickness, ImagePositionPatient,
    ImageOrientationPatient, RescaleSlope, and RescaleIntercept when present.
    """

    pydicom = _require_pydicom()
    folder = Path(input_folder)
    if not folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Input path is not a folder: {folder}")

    datasets = []
    for path in _iter_files(folder):
        try:
            ds = pydicom.dcmread(str(path), force=True)
        except Exception:
            continue
        if "PixelData" not in ds:
            continue
        if getattr(ds, "Modality", "CT") not in ("CT", "OT", "SC"):
            continue
        datasets.append(ds)

    if not datasets:
        raise ValueError(f"No readable DICOM slices with PixelData found in {folder}")

    first = datasets[0]
    try:
        row_cosine = _normalize(first.ImageOrientationPatient[:3])
        column_cosine = _normalize(first.ImageOrientationPatient[3:6])
        normal = _normalize(np.cross(row_cosine, column_cosine))
        origin = np.asarray(first.ImagePositionPatient, dtype=np.float64)
    except Exception as exc:
        raise ValueError(
            "DICOM slices must contain ImageOrientationPatient and ImagePositionPatient."
        ) from exc

    def slice_position(ds) -> float:
        ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
        return float(np.dot(ipp, normal))

    datasets.sort(key=slice_position)
    positions = np.asarray([slice_position(ds) for ds in datasets], dtype=np.float64)

    pixel_spacing = np.asarray(first.PixelSpacing, dtype=np.float64)
    if pixel_spacing.size != 2:
        raise ValueError("PixelSpacing must contain row and column spacing.")
    row_spacing = float(pixel_spacing[0])
    column_spacing = float(pixel_spacing[1])

    warnings: list[str] = []
    for idx, ds in enumerate(datasets):
        try:
            this_spacing = np.asarray(ds.PixelSpacing, dtype=np.float64)
            if not np.allclose(this_spacing, pixel_spacing, atol=1e-4):
                warnings.append(f"Slice {idx} has different PixelSpacing: {this_spacing}")
        except Exception:
            warnings.append(f"Slice {idx} is missing PixelSpacing.")
        try:
            this_iop = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
            first_iop = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
            if not np.allclose(this_iop, first_iop, atol=1e-4):
                warnings.append(f"Slice {idx} has different ImageOrientationPatient.")
        except Exception:
            warnings.append(f"Slice {idx} is missing ImageOrientationPatient.")

    if len(datasets) > 1:
        diffs = np.diff(positions)
        positive_diffs = np.abs(diffs)
        slice_spacing = float(np.median(positive_diffs))
        if slice_spacing <= 0:
            raise ValueError("Computed non-positive slice spacing from ImagePositionPatient.")
        max_dev = float(np.max(np.abs(positive_diffs - slice_spacing)))
        if max_dev > max(0.1, 0.05 * slice_spacing):
            warnings.append(
                "Slice spacing is not uniform; median spacing "
                f"{slice_spacing:.4g} mm, max deviation {max_dev:.4g} mm."
            )
    else:
        slice_spacing = float(getattr(first, "SliceThickness", 1.0))
        warnings.append("Only one slice found; using SliceThickness as z spacing.")

    try:
        raw = np.stack([ds.pixel_array for ds in datasets], axis=0)
    except Exception as exc:
        raise RuntimeError(
            "Could not decode DICOM PixelData. If compressed, install the needed "
            "pydicom pixel data handler, such as pylibjpeg."
        ) from exc

    # Array axes are (slice, row, column). DICOM's first IOP vector points along
    # increasing image columns; the second points along increasing image rows.
    axis_directions = np.stack([normal, column_cosine, row_cosine], axis=0)
    sorted_origin = np.asarray(datasets[0].ImagePositionPatient, dtype=np.float64)

    return CTVolume(
        data=raw,
        spacing=(slice_spacing, row_spacing, column_spacing),
        axis_directions=axis_directions,
        origin=sorted_origin,
        datasets=datasets,
        warnings=warnings,
    )


def convert_to_hu(volume: CTVolume | np.ndarray, datasets: Optional[Sequence] = None) -> np.ndarray:
    """Convert stored CT pixel values to Hounsfield Units using slope/intercept."""

    if isinstance(volume, CTVolume):
        data = volume.data
        datasets = volume.datasets
    else:
        data = volume

    data = data.astype(np.float32, copy=False)
    if not datasets:
        return data

    if len(datasets) != data.shape[0]:
        raise ValueError("Number of DICOM datasets must match the number of slices.")

    hu = np.empty_like(data, dtype=np.float32)
    for idx, ds in enumerate(datasets):
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu[idx] = data[idx] * slope + intercept
    return hu


def resample_volume(
    volume: np.ndarray,
    spacing: Sequence[float],
    output_spacing: Optional[Sequence[float]] = None,
    isotropic: bool = False,
    order: int = 1,
) -> tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Resample a volume to isotropic spacing or a user-specified spacing.

    Parameters are in array axis order: (z, row, column).
    """

    spacing_arr = np.asarray(spacing, dtype=np.float64)
    if spacing_arr.size != 3 or np.any(spacing_arr <= 0):
        raise ValueError("spacing must contain three positive values: z,row,column.")

    if output_spacing is not None:
        target = np.asarray(output_spacing, dtype=np.float64)
    elif isotropic:
        target = np.repeat(float(np.min(spacing_arr)), 3)
    else:
        return volume, tuple(float(v) for v in spacing_arr)

    if target.size != 3 or np.any(target <= 0):
        raise ValueError("output_spacing must contain three positive values: z,row,column.")

    try:
        from scipy.ndimage import zoom
    except ImportError as exc:
        raise RuntimeError("scipy is required for volume resampling. Install with: pip install scipy") from exc

    zoom_factors = spacing_arr / target
    resampled = zoom(volume, zoom=zoom_factors, order=order)
    return resampled.astype(volume.dtype, copy=False), tuple(float(v) for v in target)


def _axis_for_direction(
    axis_directions: np.ndarray,
    target_direction: np.ndarray,
    candidates: Optional[Sequence[int]] = None,
) -> int:
    if candidates is None:
        candidates = range(axis_directions.shape[0])
    target = _normalize(target_direction)
    scores = [(abs(float(np.dot(axis_directions[axis], target))), axis) for axis in candidates]
    scores.sort(reverse=True)
    best_score, best_axis = scores[0]
    if best_score < 0.75:
        raise ValueError(
            "Cannot map requested patient direction to volume axes. "
            "For strongly oblique data, resample to a patient-aligned grid first."
        )
    return best_axis


def _reorient_to_patient_axes(
    volume: np.ndarray,
    spacing: Sequence[float],
    axis_directions: np.ndarray,
) -> tuple[np.ndarray, Tuple[float, float, float]]:
    """Return volume axes as (+superior, +posterior, +left)."""

    targets = [LPS_SUPERIOR, LPS_POSTERIOR, LPS_LEFT]
    source_axes: list[int] = []
    for target in targets:
        candidates = [axis for axis in range(3) if axis not in source_axes]
        source_axes.append(_axis_for_direction(axis_directions, target, candidates=candidates))

    reoriented = np.transpose(volume, axes=source_axes)
    new_spacing = [float(spacing[axis]) for axis in source_axes]
    for new_axis, source_axis in enumerate(source_axes):
        if float(np.dot(axis_directions[source_axis], targets[new_axis])) < 0:
            reoriented = np.flip(reoriented, axis=new_axis)

    return reoriented, tuple(new_spacing)


def _project_along_axis(
    volume: np.ndarray,
    spacing: Sequence[float],
    projection_axis: int,
    method: str,
    mu_water: float,
) -> np.ndarray:
    method = method.lower()
    if method == "mean":
        return np.mean(volume, axis=projection_axis)
    if method == "mip":
        return np.max(volume, axis=projection_axis)
    if method == "attenuation":
        # Convert HU to approximate linear attenuation coefficient at a single
        # effective energy: mu = mu_water * (HU / 1000 + 1). Air becomes ~0.
        mu = mu_water * (volume.astype(np.float32) / 1000.0 + 1.0)
        mu = np.clip(mu, 0.0, None)
        return np.sum(mu, axis=projection_axis) * float(spacing[projection_axis])
    raise ValueError("method must be one of: mean, mip, attenuation.")


def _generate_angle_projection(
    volume_hu: np.ndarray,
    spacing: Sequence[float],
    axis_directions: np.ndarray,
    method: str,
    angle_degrees: float,
    mu_water: float,
) -> ProjectionResult:
    """Generate an axial-plane oblique projection by rotating the patient-aligned volume."""

    try:
        from scipy.ndimage import rotate, zoom
    except ImportError as exc:
        raise RuntimeError(
            "scipy is required for arbitrary-angle projection. Install with: pip install scipy"
        ) from exc

    standard, standard_spacing = _reorient_to_patient_axes(
        volume_hu, spacing, axis_directions
    )
    z_spacing, y_spacing, x_spacing = standard_spacing
    in_plane_spacing = min(y_spacing, x_spacing)

    if not np.isclose(y_spacing, x_spacing, rtol=0.01, atol=0.01):
        zoom_factors = (1.0, y_spacing / in_plane_spacing, x_spacing / in_plane_spacing)
        standard = zoom(standard, zoom=zoom_factors, order=1)
        y_spacing = x_spacing = in_plane_spacing

    # Rotate the transverse plane so the requested ray direction aligns with
    # the posterior axis, then project through that axis.
    fill_value = -1000.0
    rotated = rotate(
        standard,
        angle=float(angle_degrees),
        axes=(1, 2),
        reshape=True,
        order=1,
        mode="constant",
        cval=fill_value,
        prefilter=False,
    )

    projection = _project_along_axis(
        rotated,
        (z_spacing, y_spacing, x_spacing),
        projection_axis=1,
        method=method,
        mu_water=mu_water,
    )
    image = np.flip(projection, axis=0)

    angle = math.radians(float(angle_degrees))
    column_right = _normalize(math.cos(angle) * LPS_LEFT - math.sin(angle) * LPS_POSTERIOR)
    return ProjectionResult(
        image=np.asarray(image, dtype=np.float32),
        spacing=(float(z_spacing), float(x_spacing)),
        view=f"angle-{float(angle_degrees):.1f}",
        method=method.lower(),
        row_direction=-LPS_SUPERIOR,
        column_direction=column_right,
    )


def _projection_geometry(
    view: str,
    angle_degrees: Optional[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    view_key = view.lower().replace("_", "-")
    row_down = -LPS_SUPERIOR

    if angle_degrees is not None or view_key in ("angle", "oblique", "arbitrary"):
        angle = 0.0 if angle_degrees is None else math.radians(float(angle_degrees))
        projection = math.sin(angle) * LPS_LEFT + math.cos(angle) * LPS_POSTERIOR
        column_right = math.cos(angle) * LPS_LEFT - math.sin(angle) * LPS_POSTERIOR
        return _normalize(projection), row_down, _normalize(column_right), f"angle-{math.degrees(angle):.1f}"

    if view_key in ("ap", "pa"):
        projection = LPS_POSTERIOR if view_key == "ap" else -LPS_POSTERIOR
        return projection, row_down, LPS_LEFT, view_key.upper()

    if view_key in ("lateral", "left-lateral", "left"):
        return LPS_LEFT, row_down, LPS_POSTERIOR, "left-lateral"

    if view_key in ("right-lateral", "right"):
        return -LPS_LEFT, row_down, -LPS_POSTERIOR, "right-lateral"

    raise ValueError(
        "view must be AP, PA, left-lateral, right-lateral, lateral, or angle."
    )


def generate_projection(
    volume_hu: np.ndarray,
    spacing: Sequence[float],
    axis_directions: Optional[np.ndarray] = None,
    view: str = "AP",
    method: str = "attenuation",
    angle_degrees: Optional[float] = None,
    mu_water: float = 0.020,
) -> ProjectionResult:
    """
    Forward-project a HU volume into a simulated topogram.

    The input volume is in array order (slice, row, column). The optional
    axis_directions array must contain the patient LPS direction of each array
    axis in the same order.
    """

    if volume_hu.ndim != 3:
        raise ValueError("volume_hu must be a 3D array in (slice,row,column) order.")
    spacing_tuple = tuple(float(v) for v in spacing)
    if len(spacing_tuple) != 3 or any(v <= 0 for v in spacing_tuple):
        raise ValueError("spacing must contain three positive values.")

    if axis_directions is None:
        axis_directions = np.stack([LPS_SUPERIOR, LPS_POSTERIOR, LPS_LEFT], axis=0)
    axis_directions = np.asarray(axis_directions, dtype=np.float64)
    if axis_directions.shape != (3, 3):
        raise ValueError("axis_directions must have shape (3, 3).")
    axis_directions = np.stack([_normalize(v) for v in axis_directions], axis=0)

    view_key = view.lower().replace("_", "-")
    if angle_degrees is not None or view_key in ("angle", "oblique", "arbitrary"):
        angle = 0.0 if angle_degrees is None else float(angle_degrees)
        return _generate_angle_projection(
            volume_hu,
            spacing_tuple,
            axis_directions,
            method=method,
            angle_degrees=angle,
            mu_water=mu_water,
        )

    projection_dir, row_down_dir, col_right_dir, view_label = _projection_geometry(
        view, angle_degrees
    )

    projection_axis = _axis_for_direction(axis_directions, projection_dir)
    remaining = [axis for axis in range(3) if axis != projection_axis]
    row_axis = _axis_for_direction(axis_directions, row_down_dir, candidates=remaining)
    col_axis = [axis for axis in remaining if axis != row_axis][0]

    projection = _project_along_axis(
        volume_hu, spacing_tuple, projection_axis, method=method, mu_water=mu_water
    )

    reduced_axes = [axis for axis in range(3) if axis != projection_axis]
    image = np.transpose(
        projection,
        axes=(reduced_axes.index(row_axis), reduced_axes.index(col_axis)),
    )

    if float(np.dot(axis_directions[row_axis], row_down_dir)) < 0:
        image = np.flip(image, axis=0)
    if float(np.dot(axis_directions[col_axis], col_right_dir)) < 0:
        image = np.flip(image, axis=1)

    return ProjectionResult(
        image=np.asarray(image, dtype=np.float32),
        spacing=(spacing_tuple[row_axis], spacing_tuple[col_axis]),
        view=view_label,
        method=method.lower(),
        row_direction=row_down_dir,
        column_direction=col_right_dir,
    )


def postprocess_topogram(
    projection: ProjectionResult | np.ndarray,
    window_width: Optional[float] = None,
    window_level: Optional[float] = None,
    invert: bool = False,
    percentile_low: float = 0.5,
    percentile_high: float = 99.5,
) -> np.ndarray:
    """
    Window, normalize, optionally invert, and convert a projection to uint8.
    """

    arr = projection.image if isinstance(projection, ProjectionResult) else projection
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if window_width is not None or window_level is not None:
        if window_width is None or window_level is None:
            raise ValueError("window_width and window_level must be provided together.")
        low = float(window_level) - float(window_width) / 2.0
        high = float(window_level) + float(window_width) / 2.0
    else:
        low, high = np.percentile(arr, [percentile_low, percentile_high])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low = float(np.min(arr))
            high = float(np.max(arr))
        if high <= low:
            high = low + 1.0

    normalized = (np.clip(arr, low, high) - low) / (high - low)
    if invert:
        normalized = 1.0 - normalized
    return (normalized * 255.0 + 0.5).astype(np.uint8)


def _save_png(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2

        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"cv2.imwrite returned false for {output_path}")
        return
    except ImportError:
        pass

    try:
        from PIL import Image

        Image.fromarray(image).save(output_path)
        return
    except ImportError:
        pass

    try:
        import matplotlib.pyplot as plt

        plt.imsave(output_path, image, cmap="gray", vmin=0, vmax=255)
        return
    except ImportError as exc:
        raise RuntimeError(
            "Saving PNG requires opencv-python, Pillow, or matplotlib."
        ) from exc


def _dicom_ds(value: float) -> str:
    """Format a DICOM DS value while staying within the 16-character limit."""

    return f"{float(value):.8g}"


def _quantize_for_dicom(
    values: np.ndarray,
    method: str,
) -> tuple[np.ndarray, float, float, str]:
    """
    Convert floating projection values to signed 16-bit pixels plus rescale.

    Mean and MIP projections are CT-derived HU maps, so keep a direct
    stored-value-to-HU mapping whenever possible. Other projection types are
    quantitative derived maps and use a linear rescale to preserve decimals.
    """

    arr = np.asarray(values, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    method_key = method.lower()

    if method_key in ("mean", "mip"):
        rounded = np.rint(arr)
        if float(np.min(rounded)) >= -32768.0 and float(np.max(rounded)) <= 32767.0:
            return rounded.astype(np.int16), 1.0, 0.0, "HU"

    min_value = float(np.min(arr))
    max_value = float(np.max(arr))
    if max_value <= min_value:
        return np.zeros(arr.shape, dtype=np.int16), 1.0, min_value, "HU" if method_key in ("mean", "mip") else "US"

    stored_min = -32768.0
    stored_max = 32767.0
    slope = (max_value - min_value) / (stored_max - stored_min)
    intercept = min_value - stored_min * slope
    stored = np.rint((arr - intercept) / slope)
    stored = np.clip(stored, stored_min, stored_max)
    rescale_type = "HU" if method_key in ("mean", "mip") else "US"
    return stored.astype(np.int16), float(slope), float(intercept), rescale_type


def _copy_patient_tags(source, target) -> None:
    for tag in (
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientSex",
        "StudyInstanceUID",
        "StudyDate",
        "StudyTime",
        "AccessionNumber",
        "ReferringPhysicianName",
    ):
        if hasattr(source, tag):
            setattr(target, tag, getattr(source, tag))


def _save_secondary_capture(
    image: np.ndarray,
    output_path: Path,
    projection: Optional[ProjectionResult],
    source_dataset=None,
) -> None:
    pydicom = _require_pydicom()
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    output_path.parent.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(output_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = getattr(source_dataset, "Modality", "OT")
    ds.ConversionType = "WSD"
    ds.SeriesInstanceUID = generate_uid()
    ds.InstanceNumber = 1
    ds.ContentDate = now.strftime("%Y%m%d")
    ds.ContentTime = now.strftime("%H%M%S")
    ds.StudyDate = getattr(source_dataset, "StudyDate", ds.ContentDate)
    ds.StudyTime = getattr(source_dataset, "StudyTime", ds.ContentTime)
    ds.PatientName = "Simulated^Topogram"
    ds.PatientID = "SIMULATED"
    if source_dataset is not None:
        _copy_patient_tags(source_dataset, ds)
    if not hasattr(ds, "StudyInstanceUID"):
        ds.StudyInstanceUID = generate_uid()

    pixel_source = projection.image if projection is not None else image
    if projection is not None:
        pixel_data, slope, intercept, rescale_type = _quantize_for_dicom(
            pixel_source, projection.method
        )
    else:
        pixel_data = np.asarray(image, dtype=np.uint8)
        slope, intercept, rescale_type = 1.0, 0.0, "US"

    ds.ImageType = ["DERIVED", "SECONDARY", "TOPOGRAM"]
    ds.Rows, ds.Columns = pixel_data.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16 if pixel_data.dtype == np.int16 else 8
    ds.BitsStored = ds.BitsAllocated
    ds.HighBit = ds.BitsStored - 1
    ds.PixelRepresentation = 1 if pixel_data.dtype == np.int16 else 0
    ds.RescaleSlope = _dicom_ds(slope)
    ds.RescaleIntercept = _dicom_ds(intercept)
    ds.RescaleType = rescale_type
    ds.SmallestImagePixelValue = int(np.min(pixel_data))
    ds.LargestImagePixelValue = int(np.max(pixel_data))
    if projection is not None:
        ds.SeriesDescription = f"Simulated {projection.view} topogram ({projection.method})"
        ds.PixelSpacing = [_dicom_ds(projection.spacing[0]), _dicom_ds(projection.spacing[1])]
        low, high = np.percentile(np.asarray(pixel_source, dtype=np.float32), [0.5, 99.5])
        if np.isfinite(low) and np.isfinite(high) and high > low:
            ds.WindowCenter = _dicom_ds((float(low) + float(high)) / 2.0)
            ds.WindowWidth = _dicom_ds(float(high) - float(low))
        ds.DerivationDescription = (
            "Quantitative simulated topogram / DRR-like projection from reconstructed CT "
            "slices. Mean and MIP pixel values are CT-derived HU after applying rescale; "
            "attenuation pixel values are line-integral attenuation after applying rescale."
        )
    else:
        ds.SeriesDescription = "Simulated topogram"
    ds.PixelData = np.ascontiguousarray(pixel_data).tobytes()
    ds.save_as(str(output_path), write_like_original=False)


def save_output(
    image: np.ndarray,
    output_path: str | Path,
    projection: Optional[ProjectionResult] = None,
    source_dataset=None,
) -> None:
    """Save a uint8 topogram as PNG/JPEG/TIFF or DICOM Secondary Capture."""

    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix in (".dcm", ".dicom"):
        _save_secondary_capture(image, path, projection, source_dataset=source_dataset)
    else:
        _save_png(image, path)


def _parse_spacing(text: Optional[str]) -> Optional[Tuple[float, float, float]]:
    if text is None:
        return None
    parts = [float(p.strip()) for p in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Spacing must be formatted as z,row,column")
    return tuple(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconstruct a simulated CT topogram/scout/localizer from CT DICOM slices."
    )
    parser.add_argument("--input", required=True, help="Folder containing CT DICOM slices.")
    parser.add_argument("--output", required=True, help="Output image path, e.g. topogram_AP.png.")
    parser.add_argument(
        "--output-dicom",
        default=None,
        help="Optional DICOM Secondary Capture output path, e.g. topogram_AP.dcm.",
    )
    parser.add_argument(
        "--view",
        default="AP",
        choices=["AP", "PA", "lateral", "left-lateral", "right-lateral", "angle"],
        help="Projection view.",
    )
    parser.add_argument(
        "--method",
        default="attenuation",
        choices=["mean", "mip", "attenuation"],
        help="Projection method.",
    )
    parser.add_argument(
        "--angle-deg",
        type=float,
        default=None,
        help="Optional oblique projection angle in the axial plane. 0 is AP, 90 is lateral.",
    )
    parser.add_argument("--isotropic", action="store_true", help="Resample to isotropic voxels.")
    parser.add_argument(
        "--spacing",
        type=_parse_spacing,
        default=None,
        help="Resample spacing as z,row,column in mm, e.g. 1,1,1.",
    )
    parser.add_argument("--window-width", type=float, default=None, help="Output window width.")
    parser.add_argument("--window-level", type=float, default=None, help="Output window level.")
    parser.add_argument("--invert", action="store_true", help="Invert final grayscale.")
    parser.add_argument(
        "--mu-water",
        type=float,
        default=0.020,
        help="Approximate water attenuation coefficient in 1/mm for attenuation projection.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    ct = load_dicom_series(args.input)
    for warning in ct.warnings:
        print(f"Warning: {warning}")

    hu = convert_to_hu(ct)
    hu, spacing = resample_volume(
        hu,
        ct.spacing,
        output_spacing=args.spacing,
        isotropic=args.isotropic,
    )

    projection = generate_projection(
        hu,
        spacing,
        axis_directions=ct.axis_directions,
        view=args.view,
        method=args.method,
        angle_degrees=args.angle_deg,
        mu_water=args.mu_water,
    )
    image = postprocess_topogram(
        projection,
        window_width=args.window_width,
        window_level=args.window_level,
        invert=args.invert,
    )

    source_ds = ct.datasets[0] if ct.datasets else None
    save_output(image, args.output, projection=projection, source_dataset=source_ds)
    if args.output_dicom:
        save_output(image, args.output_dicom, projection=projection, source_dataset=source_ds)

    print(
        f"Saved {projection.view} {projection.method} topogram: "
        f"{image.shape[1]}x{image.shape[0]} pixels, "
        f"spacing row/col={projection.spacing[0]:.4g}/{projection.spacing[1]:.4g} mm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
