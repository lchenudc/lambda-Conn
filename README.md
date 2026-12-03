# λ-Conn: Image Recognition with λ-Connectedness

λ-Conn is an image classifier built on **λ-connectedness**. It combines hard λ-connectedness inside an image
(topology, holes, smoothness and stroke tracking) with soft λ-connectedness between images (strongest links and soft
λ-sums to the nearest training images). Added to a support vector machine, it reaches **99.56% on MNIST** with no deep learning.

In general, λ-Conn is a comprehensive recognition system based on the methodology of digital topology and the principles of fuzzy sets and fuzzy logic. 
It also uses established techniques, including k-means clustering, HOG features, support vector machines, gradient boosting and FAISS nearest-neighbour search. 
It was developed by the author in extensive collaboration with Claude, Anthropic's AI assistant.

This repository contains the complete MNIST pipeline in one file, `lambda_conn_mnist.py`.

**Paper:** Li Chen, *λ-Conn: Image Recognition with λ-Connectedness*, working paper, Zenodo, 2026.
[doi:10.5281/zenodo.24738379](https://doi.org/10.5281/zenodo.24738379)

## Results

MNIST test set (10,000 digits). All weights and settings were chosen on a validation split (the last 10,000 training digits);
the test set was scored once.

| Method | Machine 1 | Machine 2 |
|---|---|---|
| Topology vote alone (220 structural features) | 98.39% (161 errors) | 98.44% (156) |
| λ-Conn alone (no SVM) | 99.32% (68) | 99.33% (67) |
| Pixel/HOG virtual SVM alone | 99.47% (53) | 99.47% (53) |
| **SVM + λ-Conn** | **99.56% (44)** | **99.55% (45)** |

The two runs differ by one test digit; see [Reproducibility](#reproducibility).

## How it works

1. **Data.** MNIST (60,000 training and 10,000 test digits), deskewed by image moments.
2. **Topology vote: hard λ, within the image.** 220 structural features per digit, learned by gradient boosting:
   - λ-connected components, holes, stroke ends and junctions
   - holes by the corner-point formula, measured at 17 thresholds:
     *h* = 1 + (|inward corner points| − |outward corner points|) / 4
   - smoothness of loops and outline, and fine shape (stem, crossbar, open top)
   - human-intent tracking: distance-ordered thinning, spur pruning, depth-first tracking of the skeleton,
     turning events, with λ = 1 for straight moves, −0.01 for turns and −0.25 for sharp turns
   - bars and junctions, ends and loops, the place of the sharpest turn, and stroke-end positions
3. **Geometric votes: soft λ, between images.** The dissimilarity is α(*u*, *v*) = |*v* − *u*| / (|*v*| + |*u*|),
   on a 200-dimensional PCA of pixels and HOG. Each training digit also has 10 copies (8 one-pixel shifts, ±8° rotations).
   The training images of each class form a two-level k-means pyramid (10 centres × 10 leaves). A test digit is routed to
   its nearest leaves and compared with the real training images in them, giving per class:
   - **strongest link** *G*: the smallest α
   - **soft λ-sum** *L*: log Σ *w*⁸ over the 10 strongest links, *w* = exp(−(α/*s*)²)
4. **Virtual SVM.** An RBF SVM (C = 10) on the same 200 numbers, retrained on its support vectors plus their shifted and
   rotated copies.
5. **Fusion.** Score = SVM + *a*·log P(topology) − *b*·*G* + *c*·*L*. The weights (*a*, *b*, *c*) are chosen on validation:
   models trained on the first 50,000 digits, scored on the last 10,000. All models are then rebuilt on 60,000 digits and
   the test set is scored once.

## Requirements

- Python 3.9 or later
- about 6 GB of memory
- packages:

```
pip install numpy scipy scikit-learn scikit-image faiss-cpu
```

## Usage

```
python lambda_conn_mnist.py
```

MNIST is downloaded automatically from a GitHub mirror of the original files. Options:

| Option | Meaning | Default |
|---|---|---|
| `--work DIR` | folder for downloads and cached stages | `lambda_conn_work` |
| `--mnist FILE` | use a local `mnist.npz` (arrays `Xtr`, `ytr`, `Xte`, `yte`) instead of downloading | — |
| `--jobs N` | number of parallel processes | number of cores, at most 8 |

Every stage is saved in the work folder, so an interrupted run continues where it stopped when you run the same command again.

**Running time:** about 40 minutes to 2 hours, depending on the machine. Most of it is the 220 structural features.

## Output

```
================ MNIST test (10,000 digits) ================
topology vote alone                 98.39%  (161 errors)
lambda-Conn alone (no SVM)          99.32%  (68 errors)
pixel/HOG virtual SVM alone         99.47%  (53 errors)
SVM + lambda-Conn                   99.56%  (44 errors)   [weights on validation: topology 0.2, strongest link 20, soft lambda-sum 0; validation 99.57%]
```

The test predictions are saved in `lambda_conn_work/pred_test.npy`.

## Reproducibility

Two stages can vary slightly between machines and library versions:

- the **gradient-boosting topology vote** (scikit-learn)
- the **k-means pyramid** (FAISS)

Validation may then choose slightly different fusion weights. On two machines the final result was 99.56% and 99.55%,
one test digit apart, while the SVM alone was identical (53 errors). A result within a few test digits of 44 errors is a
faithful reproduction.

## Citation

```bibtex
@misc{chen2026lambdaconn,
  author    = {Chen, Li},
  title     = {{$\lambda$-Conn}: Image Recognition with $\lambda$-Connectedness},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24738379},
  note      = {Working paper}
}
```

## License

The paper is released under CC BY 4.0. *(Choose a license for the code, for example MIT, and add a `LICENSE` file.)*
