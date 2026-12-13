# The thesis notebook and the package

[`notebooks/chair_gan_thesis.ipynb`](../notebooks/chair_gan_thesis.ipynb) is the notebook used
for the thesis, kept **as it was** (comments in Spanish). It was written as a workbench, not as
a script to run from top to bottom:

- It runs on Google Colab with the data on Google Drive, with the Kaggle paths left as comments.
- It defines **three generators** and **two training loops** in separate cells, and the user runs
  the one wanted ("ejecutamos uno de los 3 siguientes generadores").
- Separate cells save and reload weights, plot the losses and generate new chairs.
- The outputs (images and plots) were not saved in the file.

The package in [`src/chairgan`](../src/chairgan) turns the same networks and training loops into
code that can be run, tested and configured:

| Notebook | Package |
|---|---|
| Three `class G` cells, run one of them | `GeneratorV1`, `GeneratorV2`, `GeneratorV3` and `build_generator("v1" \| "v2" \| "v3")` |
| `class D` cell | `Discriminator` |
| "Entrenador 1" and "Entrenador 2" cells | `train_step(..., g_steps=1 \| 2)` |
| Hyperparameters in cells | [`configs/train.yaml`](../configs/train.yaml) |
| Colab / Drive paths | `--data` and `--out` arguments |
| No seed | `seed` in the configuration; two runs with the same seed give the same losses |
| Random noise for each sample grid | Fixed noise, so the same chairs can be followed across epochs |
| Weights saved at the end | Checkpoints every `checkpoint_every` epochs and at the end |

The layers are identical, in the same order and with the same names. The test
[`tests/test_architectures_match_thesis.py`](../tests/test_architectures_match_thesis.py) runs
the notebook cells, builds its networks and checks that every weight has the same name and shape
as in the package, so weights saved by the notebook load directly into it.

## Known issues in the original notebook

They are left as they were, so the notebook still shows the code of the thesis; the package
fixes them.

- **Generator 3 cannot run as written.** Its `forward` method is indented outside the class,
  so PyTorch does not find it. `GeneratorV3` defines it inside the class.
- **Generator 2 defines `forward` twice.** Both versions do the same, so it has no effect.
- **The `results/` folder is created with `!mkdir`** in a cell marked "do not run on Colab",
  while the save paths point to Drive. The package creates its output folders itself.
- **The last batch of each epoch has 27 images** (1,403 = 43 × 32 + 27). It is harmless, but it
  explains why the saved sample grids have an incomplete last row.
