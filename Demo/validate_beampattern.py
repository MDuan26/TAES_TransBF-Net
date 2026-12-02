"""Validate the -10 degree and [-10,16] degree full beampatterns."""
from validation.runner import main

if __name__ == '__main__':
    main(allowed=['beampattern_single', 'beampattern_double'])
