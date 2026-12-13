# Experiments

Training a GAN is unstable: the generator and the discriminator learn against each other, and if
one gets too far ahead the other stops learning. The thesis therefore compared learning rates,
training lengths, update schemes and architectures, and judged each run by its loss curves and
by looking at the generated chairs.

## Learning-rate runs

Thirteen runs were logged with their loss curve and a batch of generated chairs (thesis annex
*Entrenamientos*). The table is also in [`results/tables/experiments.csv`](../results/tables/experiments.csv).

| Run | LR discriminator | LR generator | Epochs | Note |
|---:|---:|---:|---:|---|
| 1 | 0.0002 | 0.0001 | 400 | Sample images were not saved |
| 2 | 0.0002 | 0.0002 | 400 | |
| 3 | 0.0002 | 0.0003 | 400 | |
| 4 | 0.0002 | 0.001 | 400 | |
| 5 | 0.0001 | 0.0002 | 400 | |
| 6 | 0.00005 | 0.0002 | 400 | |
| 7 | 0.00001 | 0.0002 | 600 | |
| 8 | 0.00001 | 0.0002 | +400 | Continuation of run 7 |
| 9 | 0.0001 | 0.002 | 400 | |
| 10 | 0.0002 | 0.0004 | 400 | |
| 11 | 0.0002 | 0.0003 | 400 | Repeat of run 3 |
| 12 | 0.0002 | 0.0003 | +300 | Continuation of run 11 |
| 13 | 0.0001 | 0.0001 | 400 | Wasserstein loss (WGAN) instead of binary cross-entropy |

## What was learned

- **Learning rates.** Equal rates, or a slightly higher rate for the generator, gave the best
  chairs: generator/discriminator 0.0002/0.0002 and 0.0003/0.0002. Several quite different
  combinations still produced acceptable results.
- **Training length.** More epochs did not mean better chairs. The best images appeared between
  epochs 200 and 300. With a very low discriminator rate (below 0.0001), signs of *mode
  collapse*, where the generator keeps producing near-identical chairs, appeared from about epoch
  450–500.
- **The discriminator wins.** In most runs the discriminator loss falls close to zero within the
  first epochs while the generator loss keeps rising. The discriminator separates real from
  generated chairs easily, and the generator learns from an ever weaker signal. Lowering the
  discriminator's learning rate (runs 5–8) and the 2:1 update scheme (two generator updates per
  discriminator update) were both attempts to rebalance the two networks.
- **Discriminator changes.** Adding MaxPool after each convolution did not visibly improve the
  chairs, but it made the discriminator loss smoother. Dropout (0.3) kept the quality of
  late-epoch images more even, instead of degrading with over-training. A small dense head
  (4608 → 100 → 1) replaced the last convolutional block.
- **Generator changes.** The deeper generators gave slightly sharper chairs with more detail and
  a better perspective, but only when the number of filters grew with the number of layers.

The log does not record which generator and update scheme each run used, so the table only
shows what was recorded.

![Generator and discriminator losses over 400 epochs](../results/thesis/loss_curve_400_epochs.png)

*Losses of one 400-epoch run: the discriminator loss (red) falls towards zero while the
generator loss (blue) keeps climbing. This is the imbalance described above.*

## Ideas not tried in the thesis

These are standard ways to make GAN training more stable and to measure it, left as next steps:

- **Label smoothing** (real label 0.9 instead of 1) and **instance noise**, which make the
  discriminator less confident.
- **Spectral normalisation** in the discriminator, or a **WGAN-GP** loss (run 13 tried a plain
  WGAN).
- **A numerical quality score** such as FID or KID, computed against the training set every few
  epochs, so the best epoch is chosen by a number rather than by eye.
- **Fixed noise** for the sample grids, so that the same chairs can be followed across epochs.
  The training code in this repository already does this.
