# Mask-Tuning upstream and compatibility changes

Source: https://github.com/WoosukKwon/retraining-free-pruning

Pinned commit: `806ac5a6ff53b4978e5330d45a3de692493e4d0b`.

The files outside `compat/` are unchanged upstream snapshots, including the original README and copyright notice. The `compat/` directory contains the runtime port for BERT MRPC. This is an integration of the official implementation, not a claim of identical numerical results or pruning time.

Changes in the runtime copies:

- `prune/fisher.py`, `prune/search.py`, `prune/rescale.py`: replace CUDA-only tensor creation/transfers with the input/model device. The search, rearrangement, and layer reconstruction equations are retained.
- `search_mac`: stop considering head counts whose head cost alone exceeds the budget; the upstream clamp of negative neuron counts to zero could otherwise admit infeasible head-only candidates. Initialize the best score below zero so all-zero importance does not leave indices undefined.
- `utils/arch.py`: explicitly construct BERT layer inputs to handle modern keyword arguments; avoid the upstream `encoder.layers` typo; device-independent hooks and robust padding removal.
- `utils/linalg.py`: solve the same shifted, damped LSMR system with SciPy float64 instead of CuPy, then cast back to the input dtype; fix the undefined `solution` variable for a one-variable system. Float64 avoids overflow in SciPy's float32 condition diagnostics. Record solver stop codes, iterations, and scale magnitudes. Numerical roundoff and runtime may differ.
- MAC search is used, not latency lookup tables. The separate driver includes the unpruned 1.0 baseline without passing 1.0 to upstream search, which requires a constraint below 1.

Keep these files and notices with redistributed code. No new license is asserted for upstream files.

Rescale solver correction after inspecting real MRPC logs:
- Iteration limit (LSMR stop7) previously caused the upstream rescale loop to break early. On non-success, the compatibility solver now diagonalizes the symmetric normal-equation matrix A and computes the solution of the SAME shifted damped problem min ||A*x-(B-A*1)||^2 + ||x||^2, then returns x+1. It does not change the loss or retrain weights. Solver audit records whether this fallback was used. The existing scale magnitude safety stop remains.
