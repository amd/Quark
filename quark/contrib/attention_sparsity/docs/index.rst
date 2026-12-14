Attention Sparsity (Skip-Softmax Attention / BLASST)
======================================================

BLASST (Skip-Softmax Attention, arXiv:2512.12087) is a block-sparse attention
technique that skips key blocks whose contribution to the softmax normalizer is
negligible. This component calibrates, for a given model, the
``scale_factor = a * exp(b * target_sparsity)`` coefficients a serving kernel uses
to derive its runtime skip threshold from a target sparsity.

See the package `README <../README.md>`_
for the full calibration API, a runnable Quick Start, and worked examples.
