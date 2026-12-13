# Data

The training images are **not included in the repository**. They belong to the
[**Antic Chairs**](https://www.kaggle.com/datasets/arminajdehnia/antic-chairs) dataset by Armin
Azhdehnia on Kaggle, whose page does not state a licence, so they are not redistributed here.

| | |
|---|---|
| Images | 1,403 photographs and renders of chairs (`antic_chairs/*_100x100.jpg`) |
| Size | 100 × 100 px, RGB, mostly on a white or light-grey background |
| Variety | Many styles, materials, colours and viewpoints: dining, office, lounge, antique… |

## How to get it

- **On Kaggle:** open a notebook, click *Add Input* and search for "Antic Chairs". The images
  appear in `/kaggle/input/antic-chairs/antic_chairs/`, so the training command is

  ```bash
  python -m chairgan.train --data /kaggle/input/antic-chairs --out runs/final
  ```

- **On your computer:** download the dataset from the Kaggle page and unzip it into `data/`,
  so that the images are in `data/antic_chairs/`. The folder is ignored by Git.

  ```bash
  python -m chairgan.train --data data --out runs/final
  ```

## Preprocessing

Each image is resized to 64 × 64 px and turned into a tensor with values in [0, 1]
([`src/chairgan/data.py`](../src/chairgan/data.py)). There is no further normalisation, because
the generators end with a sigmoid and also produce values in [0, 1].

Some of the later thesis runs used an augmented copy of the dataset stored on Google Drive
(folder `sillas_100ext_aum`, see the notebook). The augmentation step itself is not part of the
notebook.
