import os
import librosa
import pickle
from func1 import generate_spectrogram
from func2 import filter_log_peaks
from func3 import generate_fingerprint

def build_database(music_folder, db_path='fingerprint_db.pkl'):
    db = {}
    song_mapping = {}

    for idx, filename in enumerate(os.listdir(music_folder)):
        if not filename.lower().endswith(('.mp3', '.m4a', '.wav')):
            continue
            
        song_path = os.path.join(music_folder, filename)
        print(f"🎵 Processing: {filename}")
        try:
            audio, sr = librosa.load(song_path, sr=None, mono=True)
            spec, sr = generate_spectrogram(audio, sr)
            peaks = filter_log_peaks(spec)
            song_id = f"{filename}"
            fp = generate_fingerprint(peaks, song_id)

            #In case of address collisions, append to existing list, allowing multiple entries per address
            for address, couple in fp.items():
                if address in db:
                    db[address].append(couple)  
                else:
                    db[address] = [couple]      #  Create new list with first entry

            song_mapping[song_id] = filename
            print(f"Generated {len(fp)} fingerprints")

        except Exception as e:
            print(f" Error processing {filename}: {e}")

    with open(db_path, 'wb') as f:
        pickle.dump(db, f)
    print(f" Fingerprint DB saved to {db_path}")

if __name__ == "__main__":
    build_database("music")
