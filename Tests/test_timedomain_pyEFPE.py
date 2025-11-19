import pyEFPE
import numpy as np
import time
start_runtime = time.time()

#array with parameters
params = {'mass1': 1.824,
          'mass2': 0.739,
          'e_start': 0.7,
          'spin1x': -0.44,
          'spin1y': -0.26,
          'spin1z': 0.48,
          'spin2x': -0.31,
          'spin2y': 0.01,
          'spin2z': -0.84,
          'inclination': 1.57,
          'f22_start': 10,
          'Amplitude_tol': 1e-4,
          }

#stuff for frequency array generation
seglen = 256
flow = 20
fhigh = 4096

#compute frequency array
freqs = np.arange(flow, fhigh, 1/seglen)

#initialize waveform class
start_soltime = time.time()
wf = pyEFPE.pyEFPE(params)
print("\nTime to initialize waveform class: %s seconds \n" % (time.time() - start_soltime))

#generate frequency-domain polarization
start_soltime = time.time()
hp, hc = wf.generate_waveform(freqs)
print("\nTime to compute frequency-domain polarizations: %s seconds \n" % (time.time() - start_soltime))

#compute the waveforms in the time domain from frequency domain
from scipy.fft import irfft, rfft
#compute the time array
delta_t = 1/(2*fhigh)
times = delta_t*np.arange(int(2*seglen*fhigh))
fft_len = int(2*seglen*fhigh)
#loop over polarizations
h_td = list()
for h in [hp, hc]:
	#put the low frequencies of h (they are 0)
	h_padded = np.zeros(int(seglen*fhigh), dtype=h.dtype)
	h_padded[int(seglen*flow):int(seglen*fhigh)] = h
	#perform the inverse FFT, taking into account that h is the FFT of a real signal
	h_td.append((fft_len/seglen)*irfft(h_padded, n=fft_len))

#compute time-domain waveform directly
times = times-times[-1]
start_soltime = time.time()
hp_td_direct, hc_td_direct = wf.generate_tdomain_waveform(times)
print("\nTime to compute time-domain polarizations: %s seconds \n" % (time.time() - start_soltime))

#compute frequency-domain and filtered waveforms
h_fd = list()
h_filtered = list()
for h in [hp_td_direct, hc_td_direct]:
	#compute fourier domain waveform
	h_rfft = delta_t*rfft(h)
	#create frequency mask
	frequency_mask = np.zeros(len(h_rfft), dtype=bool)
	frequency_mask[int(seglen*flow):int(seglen*fhigh)] = True
	#save it without low and high frequencies
	h_fd.append(h_rfft[frequency_mask])
	#make zero the values of rfft outside frequency range
	h_rfft[~frequency_mask] = 0
	#do the inverse fft
	h_filtered.append((fft_len/seglen)*irfft(h_rfft, n=fft_len))

from matplotlib import pyplot as plt
plt.rcParams.update({'font.size': 24})
plt.rcParams.update({'lines.linewidth': 2})

#plot frequency-domain polarization
plt.figure(figsize=(13,8))
plt.plot(freqs,  np.abs(hp), 'C0-', alpha=0.5, label=r'$|h_+|$')
plt.plot(freqs,  np.abs(h_fd[0]), 'C0--', alpha=0.5, label=r'$|h_+^\mathrm{FFT}|$')
plt.plot(freqs,  np.abs(hc), 'C1-', alpha=0.5, label=r'$|h_\times|$')
plt.plot(freqs,  np.abs(h_fd[1]), 'C1--', alpha=0.5, label=r'$|h_\times^\mathrm{FFT}|$')
plt.xlabel(r'$f$ [Hz]')
plt.xscale('log')
plt.yscale('log')
plt.legend()
plt.tight_layout()

#plot the waveform in the time domain
plt.figure(figsize=(13,8))
plt.plot(times, h_td[0], 'C0-', alpha=0.5, label=r'$h_+^\mathrm{iFFT}(t)$')
plt.plot(times, h_filtered[0], 'C0--', alpha=0.5, label=r'$h_+(t)$')
plt.plot(times, h_td[1], 'C1-', alpha=0.5, label=r'$h_\times^\mathrm{iFFT}(t)$')
plt.plot(times, h_filtered[1], 'C1--', alpha=0.5, label=r'$h_\times(t)$')
plt.axvline(wf.return_start_time(), color='k')
plt.axvline(wf.return_end_time(), color='k')
plt.xlabel(r'$t$ [s]')
plt.legend()
plt.tight_layout()


#Runtime
print("\nRuntime: %s seconds" % (time.time() - start_runtime))

plt.show()
