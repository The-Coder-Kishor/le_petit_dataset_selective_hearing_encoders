import os
import numpy as np
import pandas as pd
import mne
from pyprep.prep_pipeline import PrepPipeline
import matplotlib
matplotlib.use('Agg') # Server-friendly plotting
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATASET_ROOT = '../le_petit_dataset/ds005345-download'
OUTPUT_DIR = 'preprocessed_data'
SUBJECTS = range(1, 27) # Subjects 01 to 26

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print(f"Starting batch processing for {len(SUBJECTS)} subjects...")

for i in SUBJECTS:
    sub_str = f"sub-{i:02d}"
    vhdr_path = os.path.join(DATASET_ROOT, sub_str, 'eeg', f'{sub_str}_task-multitalker_eeg.vhdr')
    save_path = os.path.join(OUTPUT_DIR, sub_str)
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    print(f"\n{'#'*50}")
    print(f" WORKING ON: {sub_str}")
    print(f"{'#'*50}")

    try:
        # 1. LOAD DATA
        raw = mne.io.read_raw_brainvision(vhdr_path, preload=True)
        
        # 2. SET MONTAGE (The Fallback Fix)
        # Using standard 10-20 names. PyPREP needs this for spatial correlation.
        montage = mne.channels.make_standard_montage('standard_1020')
        raw.set_montage(montage, on_missing='ignore') 
        
        # 3. PyPREP (Bad Channel Detection)
        print(f"[{sub_str}] Detecting bad channels...")
        prep_params = {
            "ref_chs": "eeg",
            "reref_chs": "eeg",
            "line_freqs": np.arange(50, raw.info["sfreq"] / 2, 50),
        }
        
        # PyPREP needs a montage object directly passed to it
        prep = PrepPipeline(raw.copy(), prep_params, montage)
        prep.fit()
        
        # Log and combine all types of bads
        bad_types = ['bad_by_nan', 'bad_by_flat', 'bad_by_deviation', 
                     'bad_by_hf_noise', 'bad_by_correlation', 'bad_by_ransac']
        
        all_bads = set()
        detailed_report = []
        for b in bad_types:
            chans = prep.noisy_channels_original[b]
            all_bads.update(chans)
            detailed_report.append({'type': b, 'count': len(chans), 'channels': chans})
        
        # Save bad channel report
        pd.DataFrame(detailed_report).to_csv(os.path.join(save_path, f'{sub_str}_bad_report.csv'))
        raw.info['bads'] = list(all_bads)
        print(f"[{sub_str}] Found {len(all_bads)} bad channels. Interpolating...")

        # 4. FILTER & INTERPOLATE
        raw.interpolate_bads(reset_bads=True)
        raw.filter(1.0, 40.0, fir_design='firwin') # 1Hz high-pass is best for ICA

        # 5. ICA
        print(f"[{sub_str}] Fitting ICA (20 components)...")
        ica = mne.preprocessing.ICA(n_components=20, random_state=97, method='fastica')
        ica.fit(raw)
        
        # Save Plots
        fig_comp = ica.plot_components(show=False)
        fig_comp.savefig(os.path.join(save_path, f'{sub_str}_ica_topomaps.png'))
        plt.close(fig_comp)

        with mne.viz.use_browser_backend('matplotlib'):
            fig_src = ica.plot_sources(raw, show=False)
            fig_src.savefig(os.path.join(save_path, f'{sub_str}_ica_sources.png'))
            plt.close(fig_src)

        # 6. SAVE CLEAN DATA
        raw.save(os.path.join(save_path, f'{sub_str}_cleaned_raw.fif'), overwrite=True)
        print(f"DONE: {sub_str} processed successfully.")

    except Exception as e:
        print(f"!!! FAILED subject {sub_str}: {str(e)}")
        continue

print("\nAll subjects completed.")
