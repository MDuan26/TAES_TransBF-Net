
# TAES_TransBF-Net
Validation scripts for the TAES paper titled “Transformer-Based Beamforming Network from One-Bit Measurements” cover two beampattern scenarios and evaluate the output SINR versus the input SNR.

# Single Interference
The beamforming performance is evaluated under the settings of M = 16, N = 20, SNR = −5 dB, and SIR = −10 dB. The desired signal direction is set to 0°, while the interference direction is fixed at −10°.

As shown in Fig. 1, the proposed beamformer achieves a deeper null in the interference direction than the optimal MVDR beamformer. 
However, its output SINR is lower than that of the optimal beamformer, as presented in Fig. 2. 
This is because the optimal beamformer is obtained by applying the MVDR criterion to the theoretical interference-plus-noise covariance matrix (INCM), which aims to maximize the output SINR rather than explicitly pursuing the deepest possible null in the interference direction. 
Consequently, although the proposed beamformer can achieve deeper nulls toward the interference sources, this does not necessarily lead to a higher output SINR. 
In fact, its output SINR cannot exceed that of the optimal MVDR beamformer under the same conditions.

<p align="center">
  <img width="755" height="452" alt="BP_-10" src="https://github.com/user-attachments/assets/37731e32-fc82-40ca-874f-928d04355248" />
  <br>
  <em>Fig. 1. Normalized beampattern with an interferer at −10°.</em>
</p>

<p align="center">
  <img width="755" height="457" alt="SNR" src="https://github.com/user-attachments/assets/4ab7b4ac-0fc4-40ae-8595-3a87a8a59690" />
  <br>
  <em>Fig. 2. SINR versus SNR with an interferer at −10°.</em>
</p>

# Two Interference
The beamforming is evaluated with M = 16, N = 20, and SIR = -10 dB, where the desired direction is set at 0°.
The two interference is fixed at −10° and 16°.
<p align="center">
  <img width="751" height="451" alt="BP_-10_16" src="https://github.com/user-attachments/assets/1df969a9-9bd2-4fc4-8c96-c21d3026d702" />
  <br>
  <em>Fig. 3. Normalized beampattern with two interferers at −10° and 16°.</em>
</p>

<p align="center">
  <img width="754" height="454" alt="SNR" src="https://github.com/user-attachments/assets/7d8a0ecf-4dc1-4f72-a3c7-da32e73bf733" />
  <br>
  <em>Fig. 4. SINR versus SNR with two interferers at −10° and 16°.</em>
</p>
