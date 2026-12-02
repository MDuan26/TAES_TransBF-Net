"""Validate output SINR versus input SNR for interferers at -10 and 16 degrees."""
from validation.runner import main

if __name__ == '__main__':
    main(allowed=['sinr_snr'])
