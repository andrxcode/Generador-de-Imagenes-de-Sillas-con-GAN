"""chairgan: a DCGAN-style network that generates 64x64 chair images as design inspiration.

| Module          | Contents                                                          |
|-----------------|-------------------------------------------------------------------|
| models          | The three generators and the discriminator from the thesis        |
| data            | Image loading (Kaggle "Antic Chairs" dataset, pixels in [0, 1])   |
| train           | 1:1 and 2:1 adversarial training, seeds, samples and checkpoints  |
| sample          | Generate new chairs from saved weights                            |
| memorization    | Nearest-training-image check: are the generated chairs copies?    |
"""

__version__ = "1.1.0"
