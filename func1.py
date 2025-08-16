# func1.py
import numpy as np
import librosa
from scipy.signal import cheby1, filtfilt

def generate_spectrogram(audio, sr):
    # Downsample to 22 kHz
    if sr != 11025:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=11025)
        sr = 11025

    # Apply Chebyshev Type I low-pass filter at 5000 Hz
    b, a = cheby1(N=4, rp=0.5, Wn=5000, btype='low', fs=sr)
    filtered_audio = filtfilt(b, a, audio)

    # Apply Hamming window via STFT, window length = 1024, hop =32 
    stft = librosa.stft(filtered_audio, n_fft=1024, hop_length=32, window='hamming')
    spectrogram = np.abs(stft)
    log_spectrogram = librosa.amplitude_to_db(spectrogram, ref=np.max)
    return log_spectrogram, sr