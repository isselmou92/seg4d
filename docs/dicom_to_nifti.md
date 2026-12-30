# DICOM to NIfTI conversion (Step 1)

Step 1 (`seg4d run --steps convert`) turns a patient's raw DICOM folders into
the NIfTI + JPEG artifacts every later step depends on. Two sequence types are
handled by two different code paths.

```mermaid
flowchart LR
    subgraph VOL["Volumetric (3D + time)"]
        A1["DICOM headers only"] --> A2["group by<br/>TemporalPositionIdentifier"]
        A2 --> A3["sort by slice normal<br/>projection"]
        A3 --> A4["SimpleITK<br/>ImageSeriesReader"]
        A4 --> A5["timepoint_NN.nii.gz"]
    end
    subgraph DYN["2D dynamic (slice + time)"]
        B1["full DICOMs<br/>(pixel data)"] --> B2["sort by<br/>InstanceNumber"]
        B2 --> B3["stack + rescale"]
        B3 --> B4["seq_frames.nii.gz"]
        B2 --> B5["per-frame min-max<br/>normalise"]
        B5 --> B6["JPEG frames"]
    end
```

Entry point: `seg4d/steps/convert.py`. Both paths skip `*.7z` / `*.zip`
archives that may sit next to the unpacked DICOMs.

## Volumetric path

Sequence `2_SAG_b` -> one NIfTI per breathing timepoint.

| # | Stage | Code |
| --- | --- | --- |
| 1 | Read headers only (`stop_before_pixels=True`), group files by the `TemporalPositionIdentifier` tag, sort each group by `SliceLocation` | `io/dicom_loader.py` `parse_volumetric_dicoms` |
| 2 | Re-sort each group by projecting `ImagePositionPatient` onto the slice normal (cross product of the two `ImageOrientationPatient` vectors). This is the authoritative ordering | `io/dicom_loader.py` `convert_dicom_series_with_sitk` |
| 3 | `sitk.ImageSeriesReader` derives origin, direction and spacing from the tags and applies rescale slope/intercept | same |
| 4 | Write `timepoint_{tp:02d}.nii.gz`, asserting the slice count per timepoint | `io/nifti_writer.py` `convert_volumetric_to_nifti` |

Filenames use the DICOM's own timepoint number, so a 49-timepoint series
produces `timepoint_01 ... timepoint_49`.

## 2D dynamic path

Sequences `60_SAG_b`, `60_COR_b`, `FB_SAG_b`, `FB_COR_b` -> one NIfTI plus one
JPEG directory each.

| # | Stage | Code |
| --- | --- | --- |
| 1 | Read full datasets *including* pixel data, sort by `InstanceNumber`, capture geometry from frame 0 | `io/dicom_loader.py` `parse_2d_dynamic_dicoms` |
| 2 | Stack into a `(frames, rows, cols)` float32 array, applying `RescaleSlope` / `RescaleIntercept` | `io/nifti_writer.py` `convert_2d_dynamic_to_nifti` |
| 3 | Write one JPEG per frame after per-frame min-max normalisation to `uint8` | same |
| 4 | Take origin and in-plane direction from a single-slice SimpleITK read of frame 0; set the third spacing component to **1.0 mm** because that axis is time, not space | same |

## Resulting geometry

Verified from the NIfTI headers of the example dataset:

| | `timepoint_01.nii.gz` | `60_COR_b_frames.nii.gz` |
| --- | --- | --- |
| dim | 448 x 448 x 10 | 400 x 400 x 750 |
| pixdim (mm) | 0.9375, 0.9375, **20.0** | 1.0563, 1.0563, **1.0** |
| datatype | float64 | float32 |
| qform / sform code | 1 / 0 | 1 / 0 |
| qoffset | +141.268, +189.639, 273.536 | +262.008, -19.892, 274.744 |

* The volumetric z-spacing is **20 mm** (`SpacingBetweenSlices`), not the
  10 mm `SliceThickness` -- SimpleITK measures it from the actual slice
  positions. These 10 mm slabs 20 mm apart are exactly why
  `geometry/resample.py` resamples to 4 mm before TotalSegmentator.
* The qoffsets are the sign-flipped `ImagePositionPatient` values, confirming
  the DICOM LPS -> NIfTI RAS conversion.
* Geometry lives in the **qform** only (`sform_code = 0`). Normal for
  SimpleITK output, but relevant for tools that read the sform first.
* Array axis order is `(cols, rows, frames)`, which is why
  `steps/dynamic.py` transposes tracker masks (`resized.T`) before writing
  them back.

## Outputs

```
<data_dir>/nifti/
  conversion_metadata.json      geometry + paths, the only state shared between steps
  2_SAG_b/timepoint_NN.nii.gz
  <dyn_seq>/<dyn_seq>_frames.nii.gz
  <dyn_seq>/<dyn_seq>_frames_jpg/00000.jpg ...
```

## Caveats

* **The trackers read the JPEGs, not the NIfTI.** MedSAM2 and SAM3 both consume
  the JPEG directory; the dynamic NIfTI only supplies the affine and shape when
  results are written back. JPEG quality therefore drives segmentation quality.
* **JPEG normalisation is per-frame and pre-rescale.** `_normalize_to_uint8`
  min-max scales each frame independently from the raw pixel array, so
  brightness drifts across a sequence. That is the kind of appearance change
  that makes a video tracker lose its target -- the first thing to check if the
  dynamic results drift. A fixed window computed once per sequence would be
  more stable.
* **Rescale tags are read from frame 0 only** and applied to all frames. If a
  series varies them per frame, the dynamic NIfTI intensities are wrong (the
  JPEGs are unaffected, as they bypass rescaling).
* **Volumetric NIfTIs are float64**, doubling storage for natively 16-bit MR
  data.
