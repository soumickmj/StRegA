# Prepare data

`strega preprocess` turns raw scans into the input of the network:

1. DICOM is converted to NIfTI.
2. HD-BET removes the skull.
3. FSL FLIRT registers the brain to the SRI24 atlas.
4. FSL FAST makes the tissue map.

```bash
strega preprocess --input-folder /data --output prepared        # a folder of scans
strega preprocess --input /data/scan.nii.gz --output prepared   # one scan
```

With `--input-folder`, every NIfTI file is one scan, and so is every subfolder (one DICOM series or one NIfTI file each).

This step is optional: `train`, `calibrate` and `infer` prepare raw scans themselves. Run it first if you want to use the prepared scans
several times.

## Scans that are ready

Add `--preprocessed` for scans that are already skull-stripped and in SRI24 space, as BraTS scans are. Only the tissue map is made then.

## Output

```text
prepared/
  case_key.csv              which case is which input file
  case_001/preprocessing/
    t2_sri24.nii.gz         skull-stripped scan in SRI24 space
    brain_sri24.nii.gz      brain mask
    tissue_sri24.nii.gz     tissue map, the input of the network
    preprocessing.json      checks and the transform
```

`--keep-names` names the folders after the input files.
