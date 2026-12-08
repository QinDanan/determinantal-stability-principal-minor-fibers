# Determinantal Stability Order, Principal-Minor Fibers, and Disproof of Borcea–Brändén–Liggett Question 4.1

Explicit positive definite Hermitian examples show that determinantal stability order does not imply Loewner order, even after allowing all representatives with the same principal minors.

**Manuscript** [Read the paper (PDF)](paper/paper.pdf)  
**Status** Public preprint · **Version** v3 · 2026-12-08

## Problem and prior work

[Borcea, Brändén, and Liggett (2009)](https://doi.org/10.1090/S0894-0347-08-00618-8) asked in Question 4.1 whether the strongly Rayleigh order of determinantal generating polynomials implies Loewner order of their matrices. Diagonal unitary conjugation leaves the polynomial unchanged, so the paper also asks whether ordered matrix representatives can be found within the full principal-minor fibers.

## Main result

1. In dimension 2, the fiber-invariant implication is equivalent to Loewner comparability after diagonal unitary conjugation.
2. In dimension 3, an explicit pair has no comparable real symmetric representatives in its fibers, but admits a complex Hermitian witness.
3. In every dimension at least 4, explicit positive definite Hermitian examples have strictly ordered determinantal polynomials but no Loewner-ordered representatives in their full Hermitian fibers.

**Scope** The general complex Hermitian fiber problem in dimension 3 remains open.

## Reproduce

From the repository root, run the standalone verifier with Python, SymPy, and NumPy. The archived [JSON certificate](artifacts/bbl_q41_certificate.json) records Python 3.11.2, SymPy 1.13.3, and NumPy 2.1.3.

```bash
python3 -m pip install -r code/requirements.txt
python3 code/verify_bbl_q41.py
```

The script checks the algebraic identities and runs auxiliary numerical comparisons. A successful run prints `ALL EXACT SYMBOLIC ASSERTIONS PASSED (0 FAILURES)` and writes `bbl_q41_certificate.json` in the working directory. Use `--out` to write it elsewhere.

## Records and versions

- [Zenodo preprint v3, DOI: 10.5281/zenodo.24966028](https://doi.org/10.5281/zenodo.24966028) · Preferred paper record. The repository PDF matches the deposited file.

## Citation

See [CITATION.cff](CITATION.cff) for citation metadata.

## License

See [LICENSES.md](LICENSES.md) for the manuscript, verification code, and certificate licenses.
