# Interpretable Fault Detection with an Improved Autoencoder (CSTH benchmark)

A Python (PyTorch) implementation of the fault detection method in

> Z.-L. Ma, X.-J. Li and F.-Q. Nian, "An Interpretable Fault Detection Approach for Industrial Processes Based on Improved Autoencoder," *IEEE Transactions on Instrumentation and Measurement*, vol. 74, 2025, Art. no. 3518813.

applied to the continuous stirred tank heater (CSTH) benchmark (Thornhill, Patwardhan and Shah, *Journal of Process Control*, 18(3–4), 347–360, 2008).

## Method

The model is trained on normal data only:

- **Encoder:** the nested ISTA algorithm for multilayer convolutional sparse coding (Algorithm 1, Eqs. 5–16), unrolled into 4 layers with 4 iterations. A window of 6 sensors × 32 time steps becomes a sparse code of 10 × 2 numbers.
- **Memory module:** 50 stored patterns; the code is replaced by a weighted mix of them (cosine similarity, softmax, hard shrinkage with σ = 0.0025; Eqs. 17–22).
- **Deep SVDD:** keeps the codes of normal data close to a centre *c* (Eqs. 23–24).
- **Decoder:** rebuilds the window with the encoder's dictionaries (Eqs. 25–26).
- **Training:** total loss of Eq. 28 (η₁ = η₂ = 10⁻⁴, γ = 10⁻⁵), Adam, learning rate 10⁻³, batch 64, 100 epochs, random seed 0.
- **Detection:** reconstruction score J_rec (Eq. 29) and distance score J_dis (Eq. 30), each with a threshold equal to its largest value on normal validation windows (Eqs. 31–32), combined into J_r (Eqs. 33–34).
- **Interpretation:** exact Shapley values (SHAP) of the 6 sensors for the index J_r (Eqs. 35–38).

Two changes to the paper were needed for stable training: every dictionary atom is scaled to length 1, and each step size is kept below 1/L, where L is the largest eigenvalue of DᵀD (the ISTA convergence condition). Without them, the encoder output grew to about 10¹⁰ once the memory module was added.

## Data and test scenarios

`CSTH_Data.mat` has 2000 normal training samples and 400 test samples (1–200 normal, 201–400 faulty) of 6 process variables (x1–x6). The normal data is split in time order: samples 1–1400 for training, 1401–1700 for validation (thresholds) and 1701–2000 for Scenario B.

| Scenario | Fault |
|---|---|
| A (in the data set) | step bias on x2 from sample 201 |
| B (injected) | slow drift on x5 (0 → 3σ over 200 samples) and +1.5σ bias on x6, from sample 101 |

## Results

One run, random seed 0, laptop CPU. Delay is in windows from the start of the fault to the first alarm.

| Method | Scenario | FDR | FAR | Accuracy | F1 | Delay |
|---|---|---|---|---|---|---|
| Dictionary learning | A | 0.990 | 0.065 | 0.965 | 0.968 | 1 |
| Plain autoencoder | A | 0.965 | 0.041 | 0.962 | 0.965 | 6 |
| **Proposed model** | A | 0.925 | 0.041 | 0.940 | 0.944 | 15 |
| Dictionary learning | B | 0.935 | 0.087 | 0.929 | 0.952 | 9 |
| Plain autoencoder | B | 0.785 | 0.000 | 0.840 | 0.880 | 32 |
| **Proposed model** | B | 0.690 | 0.000 | 0.770 | 0.817 | 15 |

- SHAP identified the faulty sensors: x2 in Scenario A (mean |SHAP| 0.887; all others ≤ 0.058), and x5 (0.344) and x6 (0.195) in Scenario B.
- Combining the two scores lowered the false alarm rate of the reconstruction score from 0.136 to 0.041 (A) and from 0.391 to 0.000 (B).
- On CSTH, the proposed model did not detect more faults than the simpler methods; its main benefit was a low false alarm rate.

| | |
|---|---|
| ![Scenario A scores](Results/scenarioA_scores.png) | ![Scenario B scores](Results/scenarioB_scores.png) |
| Scores of the proposed model, Scenario A | Scores of the proposed model, Scenario B |

![FDR and FAR](Results/comparison_FDR_FAR.png)

![SHAP, Scenario A](Results/scenarioA_shap.png)

All figures are in [`Results/`](Results).

## How to run

1. Install Python 3.11 and the packages: `pip install -r requirements.txt`
2. Download `CSTH_Data.mat` from [liuxinyiwssy/Federated-dictionary-learning](https://github.com/liuxinyiwssy/Federated-dictionary-learning) and put it in the `data/` folder.
3. From this folder, run the full study: `python step9_finalfaultdetection.py`

It prints all results and saves the 8 figures in `Results/`. Training the proposed model takes a few minutes on a laptop CPU; the SHAP part adds a few more.

| File | What it does |
|---|---|
| `step1_explore.py` | loads the data |
| `step2_prepare.py` | splits and standardises the data |
| `step3_windows.py` | cuts the data into 6 × 32 windows |
| `step4_autoencoder.py` | plain convolutional autoencoder and reconstruction-error detection |
| `step5_unrolled.py` | unrolled sparse-coding encoder and decoder, as written in the paper |
| `step6_memory_Full.py` | adds the memory module and the two stability changes |
| `step7_Shap.py` | adds Deep SVDD and the combined detection index |
| `step8_full.py` | adds exact SHAP |
| `step9_finalfaultdetection.py` | the full study: Scenario A and B, comparison with dictionary learning and a plain autoencoder, all figures |

## Code sources

Parts of the code are adapted from:

- [Botao-An/NISTA_Net](https://github.com/Botao-An/NISTA_Net): unrolled nested ISTA with convolutional dictionaries
- [donggong1/memae-anomaly-detection](https://github.com/donggong1/memae-anomaly-detection): memory unit, hard shrinkage
- [lukasruff/Deep-SVDD-PyTorch](https://github.com/lukasruff/Deep-SVDD-PyTorch): Deep SVDD centre
- [liuxinyiwssy/Federated-dictionary-learning](https://github.com/liuxinyiwssy/Federated-dictionary-learning): CSTH data

## Author

Shakhawat Iqbal Ovi · [shakhawatovi.github.io](https://shakhawatovi.github.io)
