# Eight-row matrix-vector multiply

Run `RATTLE_DSP=/path/to/rattle bash rattle_opt/scripts/check.sh` from the repository root with the Rattle toolchain installed. The script uses Linux CPU 0 for the benchmark. The dependency used for this run was revision 2bf953f98f2ade10b7aca31f5a43814709d453fe.

The proofs cover the separate Rattle kernels. The harness compares their output bits with the original and tiled C loops under GCC with floating-point contraction off. The native change only tiles rows when both OpenMP and fast math are off.

The default build used GCC 16.2.1 with -O3 on a Ryzen 9 7900X3D. Six runs per model with seed 42 and temperature zero produced identical stdout across the original, unrolled and compact tiled versions. CPU times include process startup. Wall times varied under load.
