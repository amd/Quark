.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

Calibration Methods
===================

AMD Quark for PyTorch supports the following calibration methods:

-  **MinMax Calibration Method**: The ``MinMax`` calibration method for computing the quantization parameters based on the running min and max values. This method uses the tensor min/max statistics to compute the quantization parameters. The module records the running minimum and maximum of incoming tensors and uses these statistics to compute the quantization parameters.
-  **Percentile Calibration Method**: The ``Percentile`` calibration method, often used in robust scaling, involves scaling features based on percentile information from a static histogram, rather than using the absolute minimum and maximum values. This method is particularly useful for managing outliers in data.
-  **MSE Calibration Method**: The ``MSE`` (Mean Squared Error) calibration method records a histogram of the tensor values seen during calibration and selects the clipping threshold that minimizes the mean squared error between the original values and their quantized values.
-  **Histogram Calibration Method**: The ``Histogram`` calibration method wraps the PyTorch ``HistogramObserver``. It records a running histogram of the tensor values and searches for the minimum and maximum values that minimize the quantization error. It is selected with ``observer_method="histogrampro"`` and supports per-tensor quantization to ``uint4``, ``int8``, and ``uint8``.
