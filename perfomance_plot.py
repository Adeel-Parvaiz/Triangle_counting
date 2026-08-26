import matplotlib.pyplot as plt
import numpy as np

datasets = ['email-Eu-core', 'facebook_combined', 'com-lj.ungraph']

scalar_times = [0.0063, 0.0274, 19.21]
simd_intrinsics_times = [0.0071, 0.0324, 13.28]
openmp_times = [0.0017, 0.0077, 5.065]
hybrid_simd_openmp_times = [0.0044, 0.0076, 3.674]
hybrid_omp_simd_threads_times = [0.0011, 0.00328, 5.468]

x = np.arange(len(datasets))
width = 0.15

fig, ax = plt.subplots(figsize=(10,6))
ax.bar(x - 2*width, scalar_times, width, label='Scalar Sequential')
ax.bar(x - width, simd_intrinsics_times, width, label='SIMD Intrinsics')
ax.bar(x, openmp_times, width, label='OpenMP Threads')
ax.bar(x + width, hybrid_simd_openmp_times, width, label='Hybrid SIMD+OpenMP')
ax.bar(x + 2*width, hybrid_omp_simd_threads_times, width, label='Hybrid OpenMP SIMD+Threads')

ax.set_yscale('log')
ax.set_ylabel('Execution Time (s, log scale)')
ax.set_xlabel('Datasets')
ax.set_title('Triangle Counting Performance Across Variants')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.legend()
ax.grid(True, which="both", ls="--", linewidth=0.5)

plt.tight_layout()
plt.show()