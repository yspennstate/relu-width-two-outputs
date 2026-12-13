# Uniform approximation with two outputs needs width n+2

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087617.svg)](https://doi.org/10.5281/zenodo.25087617)

Author: Yitzchak Shmalo, The Hebrew University of Jerusalem.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25087617

For every n >= 1, deep ReLU networks of width n+1 cannot approximate every continuous map from R^n to R^2
uniformly on compact sets, so the minimal width is exactly n+2. The lower bound holds for every continuous
monotone activation and is quantitative: every network of width at most n+1 stays at uniform distance at least
1/(4096 n^6) from the explicit polynomial map

    f(x) = ( |x|^2 , x^T A x + (|x|^2 - 1)(x_1 + ... + x_n) ),   A = diag(1, ..., n),

on the ball of radius 2. The cases n = 1, n = 2 and n in {3, 4, 7, 8} were known (Park, Yun, Lee and Shin;
Hwang; Chu and Weinkove); the cases n = 5, 6 and n >= 9 are new.

DOI: [10.5281/zenodo.25087615](https://doi.org/10.5281/zenodo.25087615) (all versions; this version [10.5281/zenodo.25157400](https://doi.org/10.5281/zenodo.25157400))

## Files

- `relu-width-two-outputs.tex`, `relu-width-two-outputs.pdf`: the paper.
- `check_width.py`: checks the difference identity (1) symbolically for n = 2..9, and, at the paper's
  delta = 1/(32 n^4), the bound C >= 1/(8n), the bound on |E| and the boundary margins of Lemma 6 in floating
  point; a control with the linear term removed must fail. Run with `python check_width.py` (needs sympy and
  numpy); it prints `RESULT PASS` and exits 0 when everything holds.
