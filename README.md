# TAES_TransBF-Net
Validation scripts for the TAES paper titled “Transformer-Based Beamforming Network from One-Bit Measurements” cover two beampattern scenarios and evaluate the output SINR versus the input SNR.

# The investigation of beampattern
The beampattern is evaluated with M=16, N=20, SNR = 0 dB and SIR = -10 dB, where the desired direction is set at 0°.

1) Normalized beampattern with signal interference at −10°
<img width="755" height="452" alt="BP_-10" src="https://github.com/user-attachments/assets/37731e32-fc82-40ca-874f-928d04355248" />

2) Normalized beampattern with two interference at −10° and −16°. 
<img width="751" height="451" alt="BP_-10_16" src="https://github.com/user-attachments/assets/1df969a9-9bd2-4fc4-8c96-c21d3026d702" />

# The investigation of SINR
The beamforming is evaluated with M=16, N=20, and SIR = -10 dB, where the desired direction is set at 0°.
The two interference is fixed at −10° and −16°.

3) SINR versus SNR
<img width="754" height="454" alt="SNR" src="https://github.com/user-attachments/assets/7d8a0ecf-4dc1-4f72-a3c7-da32e73bf733" />
