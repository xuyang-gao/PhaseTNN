# High-Precision Phase-Shift Transferable Neural Networks for High-Frequency Function Approximation and PDE Solution

This paper introduces the Phase-Shift Transferable Neural Network (PhaseTNN) to address the limitations of existing neural networks in high-frequency function approximation and solving partial differential equations (PDEs). Current methods typically struggle with spectral bias, optimization stagnation, and the high computational cost of hyperparameter tuning. PhaseTNN overcomes these bottlenecks by combining phase-shift frequency decomposition with least-squares training. This approach effectively transforms intractable high-frequency problems into solvable low-frequency subproblems, eliminating the need for manual shape parameter tuning. The proposed framework includes two architectures: Parallel PhaseTNN (PPTNN) and Coupled PhaseTNN (CPTNN). Numerical evaluations demonstrate that PhaseTNN significantly outperforms standard baseline methods in both computational efficiency and approximation accuracy.

## Authors

Xuyang Gao, Liang Chen, Minqiang Xu, Jing Niu

**Paper Links:** [arXiv](https://arxiv.org/abs/2604.03186)

## Citation

Below you can find the BibTeX citation:

```bibtex
@misc{gao2026highprecisionphaseshifttransferableneural,
      title={High-Precision Phase-Shift Transferable Neural Networks for High-Frequency Function Approximation and PDE Solution}, 
      author={Xuyang Gao and Liang Chen and Minqiang Xu and Jing Niu},
      year={2026},
      eprint={2604.03186},
      archivePrefix={arXiv},
      primaryClass={math.NA},
      url={[https://arxiv.org/abs/2604.03186](https://arxiv.org/abs/2604.03186)}, 
}