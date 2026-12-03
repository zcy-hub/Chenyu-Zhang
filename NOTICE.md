# Method attribution and licensing boundaries

`revision_core.py` is an independently written Python implementation of a negative-real-axis specialization of the optimal parabolic contour algorithm for 0<alpha<1 and beta=gamma=1. The method is described in:

R. Garrappa, *Numerical evaluation of two and three parameter Mittag-Leffler functions*, SIAM Journal on Numerical Analysis 53 (2015), 1350-1369. DOI: [10.1137/140971191](https://doi.org/10.1137/140971191).

This specialization is not presented as a general multi-parameter replacement. Its numerical checks are in `validate_core.py`. The public package contains no third-party MATLAB `ml.m`, vendor source, or MATLAB configuration directories. Attribution to an algorithm does not grant permission to redistribute another author's implementation.

NumPy, SciPy, pandas, Matplotlib and other installed dependencies retain their own licenses and are not copied into this package. Research articles are cited but not redistributed.

The author-approved source-code license is MIT (`LICENSE`). The numerical data and figures use CC BY 4.0 (`DATA_LICENSE.md`). Neither license is represented as granting rights over excluded third-party material.
