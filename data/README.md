# Dataset: NEU Surface Defect Database (NEU-CLS)

This project uses the **NEU Surface Defect Database (NEU-CLS)**, a small,
widely-used benchmark of hot-rolled steel surface images (~36 MB, well
under the 500 MB budget).

- 1,800 grayscale images, 200x200 px
- 6 balanced classes, 300 images each:
  - `crazing`
  - `inclusion`
  - `patches`
  - `pitted_surface`
  - `rolled-in_scale`
  - `scratches`
- Original source: Song, K. and Yan, Y., "A noise robust method based on
  completed local binary patterns for hot-rolled steel strip surface
  defects", *Applied Surface Science*, 2013.

## Download

The dataset does not ship an official train/val/test split, so this project
creates its own deterministic stratified split at load time (`utils.stratified_split`).
Download the data from either mirror:

- Kaggle: search "NEU Surface Defect Database" (e.g. the `kaustubhdikshit/neu-surface-defect-database` mirror)
- Roboflow Universe: `neu-surface-defect-dataset`

## Expected folder layout

After downloading, arrange (or symlink) the images so this project sees:

```
data/
└── NEU-CLS/
    ├── crazing/
    │   ├── crazing_1.jpg
    │   └── ...
    ├── inclusion/
    ├── patches/
    ├── pitted_surface/
    ├── rolled-in_scale/
    └── scratches/
```

`utils.py` normalizes common alternate folder-name spellings (e.g. `Cr`,
`RS`, `rolled_in_scale`) to the canonical names above, so you don't need to
rename files exactly — just make sure each class's images live in their own
subfolder under `data/NEU-CLS/`.

If your download instead uses the abbreviated codes (`Cr`, `In`, `Pa`,
`PS`, `RS`, `Sc`) as folder names, that also works out of the box.

## Quick sanity check

```bash
python -c "from utils import DefectDataset; d = DefectDataset(root='data/NEU-CLS'); print(len(d), 'images found')"
```

You should see `1800 images found` (or close to it, depending on the mirror).
