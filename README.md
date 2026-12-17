# Compressive Single-Pixel Imaging

This repository shows the simulation portion of
"Re-ordering of Hadamard matrix using Fourier transform and gray-level
co-occurrence matrix for compressive single-pixel imaging."

## Run

```bash
python3 -m pip install -e .
PYTHONPATH=src python3 src/spi/simulate.py --quick
PYTHONPATH=src python3 src/spi/simulate.py
```

The quick run uses four sampling ratios and two repeats per condition.
The full run uses 1%-11%, 20%, three noise levels, and five repeats.
Both run four ordering candidates corresponding to the paper's CC, AS, TG,
and AI methods. CC is represented by an explicitly labeled proxy because the
reference-specific permutation is not available in this repository.

The simulator computes orderings from row indices and uses a fast
Walsh-Hadamard sensing operator, rather than materializing the full dense
Hadamard matrix. TV reconstruction also applies its normal system matrix-free.
Noiseless repeats are preserved in the CSV outputs but reconstructed only
once per condition.


## Reproducibility caveats

- The skimage boat and camera images are substitutes for the paper's
  externally supplied 110-image dataset.
- CC is a deterministic cake-cutting-inspired proxy, not the exact
  reference-implementation-specific CC permutation.
- Reconstruction uses an ADMM total-variation solver. It is not the exact
  TVAL3 implementation or parameter configuration.
- The repository does not provide physical DMD acquisition code or raw data.
