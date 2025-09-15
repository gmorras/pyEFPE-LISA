#Turn off multithreading
import os
os.environ.update(
    OMP_NUM_THREADS = '1',
    OPENBLAS_NUM_THREADS = '1',
    NUMEXPR_NUM_THREADS = '1',
    MKL_NUM_THREADS = '1',
)

# Import required packages
import pyEFPE
import numpy as np

# Define binary parameters (for additional details see pyEFPE/waveform/EFPE.py)
params = {
    'mass1': 40,       # Mass of companion 1 (solar masses)
    'mass2': 30,       # Mass of companion 2 (solar masses)
    'e_start': 0.5,     # Initial eccentricity
    'spin1x': -0.44,    # Spin components of companion 1
    'spin1y': -0.26,
    'spin1z': 0.48,
    'spin2x': -0.31,    # Spin components of companion 2
    'spin2y': 0.01,
    'spin2z': -0.84,
    'inclination': 1.57,# Initial binary inclination (radians)
    'f22_start': 8e-3,    # Starting (simulation) waveform frequency of GW 22 mode (Hz)
}

#inputs to create time array
fhigh = 0.1
seglen = 2*365.25*24*3600

#compute time array
delta_t = 1/(2*fhigh)
times = delta_t*np.arange(int(2*seglen*fhigh))
times = times-times[-1]

# Initialize pyEFPE waveform model
wf = pyEFPE.pyEFPE(params)

# Compute frequency-domain gravitational wave polarizations
hp, hc = wf.generate_tdomain_waveform(times)
