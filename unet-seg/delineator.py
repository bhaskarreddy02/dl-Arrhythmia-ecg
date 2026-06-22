import numpy as np

def compute_rms(sig):
    """
    Compute Root Mean Square (RMS) across 12 leads.
    sig shape: (num_samples, 12)
    returns: (num_samples,)
    """
    return np.sqrt(np.mean(sig ** 2, axis=-1))

def delineate_segment(sig_segment, r_peaks, fs=257):
    """
    Delineate P, QRS, and T waves for a single segment of shape (num_samples, 12).
    r_peaks: list of R-peak indices within this segment (0 to num_samples-1).
    returns: mask of shape (num_samples,) with values:
             0: Background
             1: P-wave
             2: QRS-complex
             3: T-wave
    """
    num_samples = sig_segment.shape[0]
    mask = np.zeros(num_samples, dtype=np.int32)
    rms = compute_rms(sig_segment)
    
    # Pre-calculate search window bounds in samples
    qrs_pre = int(0.05 * fs)
    qrs_post = int(0.06 * fs)
    
    p_window_pre = int(0.24 * fs)
    p_window_post = int(0.03 * fs)
    
    t_window_pre = int(0.04 * fs)
    t_window_post = int(0.35 * fs)

    for r in r_peaks:
        # 1. Delineate QRS Complex
        qrs_start_search = max(0, r - qrs_pre)
        qrs_end_search = min(num_samples, r + qrs_post)
        
        # QRS onset is the minimum before R-peak in the search window
        qrs_onset = qrs_start_search + np.argmin(rms[qrs_start_search:r+1]) if r > qrs_start_search else r
        # QRS offset is the minimum after R-peak in the search window
        qrs_offset = r + np.argmin(rms[r:qrs_end_search]) if r < qrs_end_search else r
        
        # Fallback to standard widths if onset/offset are too close
        if qrs_offset - qrs_onset < int(0.04 * fs):
            qrs_onset = max(0, r - int(0.04 * fs))
            qrs_offset = min(num_samples, r + int(0.05 * fs))
            
        mask[qrs_onset:qrs_offset+1] = 2  # QRS label
        
        # 2. Delineate T-wave
        t_start_search = min(num_samples, qrs_offset + t_window_pre)
        t_end_search = min(num_samples, qrs_offset + t_window_post)
        
        if t_start_search < t_end_search:
            # T peak is the max RMS value in the search window
            t_peak = t_start_search + np.argmax(rms[t_start_search:t_end_search])
            # T onset is the minimum between QRS offset and T peak
            t_onset = qrs_offset + np.argmin(rms[qrs_offset:t_peak+1])
            # T offset is the minimum after T peak within a short window
            t_off_search_end = min(num_samples, t_peak + int(0.12 * fs))
            if t_peak < t_off_search_end:
                t_offset = t_peak + np.argmin(rms[t_peak:t_off_search_end])
            else:
                t_offset = t_peak
                
            # Clean boundaries
            if t_onset < t_offset and t_offset - t_onset > int(0.05 * fs):
                mask[t_onset:t_offset+1] = 3  # T label
                
        # 3. Delineate P-wave
        p_start_search = max(0, qrs_onset - p_window_pre)
        p_end_search = max(0, qrs_onset - p_window_post)
        
        if p_start_search < p_end_search:
            # P peak is the max RMS value in the search window
            p_peak = p_start_search + np.argmax(rms[p_start_search:p_end_search])
            # P onset is the minimum before P peak
            p_on_search_start = max(0, p_peak - int(0.08 * fs))
            p_onset = p_on_search_start + np.argmin(rms[p_on_search_start:p_peak+1]) if p_peak > p_on_search_start else p_peak
            # P offset is the minimum between P peak and QRS onset
            p_offset = p_peak + np.argmin(rms[p_peak:qrs_onset+1])
            
            # Clean boundaries
            if p_onset < p_offset and p_offset - p_onset > int(0.04 * fs):
                mask[p_onset:p_offset+1] = 1  # P label

    return mask
