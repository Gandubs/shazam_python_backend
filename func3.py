from collections import defaultdict

def create_address(anchor, target, hop_length=32, sr=11025):
    anchor_freq = int(anchor[0])
    target_freq = int(target[0])
    # Convert frame difference to milliseconds
    delta_ms = int((target[1] - anchor[1]) * (hop_length / sr) * 1000)
    #used same address split as my references
    address = (anchor_freq << 23) | (target_freq << 14) | delta_ms
    return address 

def generate_fingerprint(peaks, song_id):
    fingerprint = {}  # Use regular dict, not defaultdict(list)
    target_zone_size = 5
    
    for i in range(len(peaks) - target_zone_size):
        anchor = peaks[i]
        for j in range(i + 1, min(i + target_zone_size + 1, len(peaks))):
            target = peaks[j]
            
            address = create_address(anchor, target)
            anchor_time_ms = int(anchor[1] * (32 / 11025) * 1000)
            fingerprint[address] = (anchor_time_ms, song_id)
    
    return fingerprint
