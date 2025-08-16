# func2.py
import numpy as np
from scipy.ndimage import maximum_filter, binary_erosion

def get_hardcoded_bands(freqs, n_fft = 1024, num_bands = 6):
    """
    Hardcoded frequency bands optimized for audio fingerprinting.
    """
            # 2048 n_fft, 6 bands - ACTIVE
    band_edges = [0, 200, 400, 800, 1600, 3200, 5000]
    
         #12 bands
    #band_edges = [100.0, 136.9, 187.6, 257.0, 352.2, 482.4, 660.2, 903.6, 1236.7, 1692.4, 2316.9, 3172.3, 5000.0]
    # ref with bin 512 	bands := []struct{ min, max int }{{0, 10}, {10, 20}, {20, 40}, {40, 80}, {80, 160}, {160, 512}}

    
    band_indices = []
    for i in range(len(band_edges) - 1):
        start_freq = band_edges[i]
        end_freq = band_edges[i + 1]
        
        # Find bin indices that fall within this frequency range
        indices = np.where((freqs >= start_freq) & (freqs < end_freq))[0]
        band_indices.append(indices)
    
    return band_indices

def filter_log_peaks(spec, sr=11025, n_fft=1024, threshold_ratio=1):
    """
    Peak detection using hardcoded frequency bands.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1/sr)
    band_indices = get_hardcoded_bands(freqs, n_fft=1024, num_bands=6)
    
    # PHASE 1: Extract ALL peaks (6 per frame)
    all_peaks = []  
    band_peaks_by_band = [[] for _ in range(6)]  # Group peaks by band for global max finding
    
    for t in range(spec.shape[1]):  # For each STFT frame
        col = spec[:, t]
        
        for band_idx, band in enumerate(band_indices):
            if len(band) == 0:
                continue
            
            band_segment = col[band]
            max_idx_in_band = np.argmax(band_segment)
            max_val = band_segment[max_idx_in_band]
            freq_idx = band[max_idx_in_band]
            
            peak_info = (freq_idx, t, max_val, band_idx)
            all_peaks.append(peak_info)
            band_peaks_by_band[band_idx].append(max_val)  # Group by band
    
    
    # PHASE 2: Find global maximum for each of the 6 bands
    band_global_maxima = []
    for band_idx in range(6):
        if band_peaks_by_band[band_idx]:
            global_max = max(band_peaks_by_band[band_idx])
            band_global_maxima.append(global_max)
    
    # PHASE 3: Compute threshold from average of 6 global maxima
    global_avg = np.mean(band_global_maxima)
    threshold = threshold_ratio * global_avg
    
    # PHASE 4: Filter all peaks using global threshold
    filtered_peaks = []
    for freq_idx, t_idx, max_val, band_idx in all_peaks:
        if max_val >= threshold:
            filtered_peaks.append([freq_idx, t_idx])
        
    return np.array(filtered_peaks)
# Legacy alias for backward compatibility
filter_vocal_peaks = filter_log_peaks
