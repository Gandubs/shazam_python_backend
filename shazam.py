import os
import pickle
import librosa
import math
from collections import Counter, defaultdict
from func1 import generate_spectrogram
from func2 import filter_log_peaks
from func3 import generate_fingerprint

DB_PATH = 'fingerprint_db.pkl'

def ms_to_min_sec(ms):
    seconds = ms / 1000
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    return f"{minutes}:{remaining_seconds:02d}"

def analyze_relative_timing(matches):
    """Relative timing analysis to score matches, otherwise songs with most matches would win, 
    not true as time coherence is more important"""
    scores = {}
    
    for song_id, times in matches.items():
        if len(times) < 2:
            scores[song_id] = 0
            continue
            
            #checking difference of differences as test song could start with an offset
        count = 0
        for i in range(len(times)):
            for j in range(i + 1, len(times)):
                sample_diff = abs(times[i][0] - times[j][0])
                db_diff = abs(times[i][1] - times[j][1])
                
                if abs(sample_diff - db_diff) < 100:
                    count += 1
        
        scores[song_id] = float(count)
    
    return scores

def identify_song(query_audio_path):
    print(f"\n Loading query audio: {query_audio_path}")
    try:
        audio, sr = librosa.load(query_audio_path, sr=None, mono=True)
    except Exception as e:
        print(f"Error loading audio: {e}")
        return

    print("Generating spectrogram...")
    spec, sr = generate_spectrogram(audio, sr)

    print("Filtering strong peaks...")
    peaks = filter_log_peaks(spec)

    print("Generating fingerprint...")
    query_fp = generate_fingerprint(peaks, song_id="query")
    print(f"Generated {len(query_fp)} unique fingerprint addresses")

    print("Loading fingerprint database...")
    with open(DB_PATH, 'rb') as f:
        db = pickle.load(f)

    print("Comparing with fingerprint database...")
    
    # Build sample fingerprint map (address -> anchor_time)
    sample_fp_map = {}
    for address, couple in query_fp.items():
        if couple:  # couple is (anchor_time, "query")
            sample_fp_map[address] = couple[0]  # anchor_time
    
    # Track multiple metrics during matching
    matches = defaultdict(list)
    timestamps = {}
    target_zones = defaultdict(lambda: defaultdict(int))  # song_id -> timestamp -> count
    
    print(f"Processing {len(sample_fp_map)} query addresses...")
    
    for address, sample_anchor_time in sample_fp_map.items():
        if address in db:
            db_entries = db[address]
            entries_to_process = db_entries
            for entry in entries_to_process:
                if isinstance(entry, tuple) and len(entry) == 2:
                    db_anchor_time, song_id = entry
                    matches[song_id].append((sample_anchor_time, db_anchor_time))
                    
                    # Track earliest timestamp
                    if song_id not in timestamps or db_anchor_time < timestamps[song_id]:
                        timestamps[song_id] = db_anchor_time
                    
                    # Count target zone density
                    target_zones[song_id][db_anchor_time] += 1

    if not matches:
        print("No match found.")
        return

    print(f"Found {sum(len(m) for m in matches.values())} total matches across {len(matches)} songs")

    # Analyze relative timing for scoring (on all matches, no pre-filtering)
    print("Starting timing analysis...")
    scores = analyze_relative_timing(matches)
    
    # Sort by score
    sorted_matches = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    print("\n🧮 Top matching songs:")
    for song_id, score in sorted_matches[:10]:
        timestamp = timestamps.get(song_id, 0)
        match_count = len(matches[song_id])
        zone_count = len(set(match[1] for match in matches[song_id]))
        print(f"🔸 Song ID: {song_id}, Score: {score:.1f}, Matches: {match_count}, Zones: {zone_count}, Timestamp: {ms_to_min_sec(timestamp)}")

    if sorted_matches:
        best_song_id, best_score = sorted_matches[0]
        best_timestamp = timestamps.get(best_song_id, 0)
        best_match_count = len(matches[best_song_id])
        print(f"\n✅ Best match: {best_song_id}, Score: {best_score:.1f}, Matches: {best_match_count}, Timestamp: {ms_to_min_sec(best_timestamp)}")

if __name__ == "__main__":
    for test_file in ["test.wav", "test.mp3", "test.m4a"]:
        if os.path.exists(test_file):
            identify_song(test_file)
            break
    else:
        print(" No supported test file found. Please add test.wav, test.mp3, or test.m4a to the directory.")
