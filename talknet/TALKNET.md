# Making the spectrograms with TalkNet

These scripts train TalkNet on the target voice and make the spectrograms that DiffWave learns from. They
are the steps of the training notebook in
[Controllable TalkNet](https://github.com/SortAnon/ControllableTalkNet), turned into separate scripts by
Jiyoon Pyo in 2022. The training settings are the same as in the notebook.

## Setup

- You need Linux, an NVIDIA GPU and a C++ compiler (`sudo apt install build-essential` on Ubuntu).
- Create the TalkNet environment from this folder. It is separate from the DiffWave one. The last command
  rebuilds two packages that otherwise fail with a numpy error:

  ```
  conda env create -f environment.yml
  conda activate mario-talknet
  pip install --force-reinstall --no-deps --no-cache-dir --no-build-isolation pesq==0.0.2 pysptk==0.1.18
  ```

  With this environment, steps 1 and 2 below were tested on Ubuntu 22.04 with 12 clips. Training was not
  tested. It uses PyTorch 1.8.1 from 2021, which may not work on newer GPUs, so try a short run first.
  If a newer package breaks something, [tested-versions.yml](tested-versions.yml) lists the versions that worked.
- Download the pretrained models with step 1 of the project's `TalkNet_Training_Offline.ipynb`. Put
  `talknet_durs.nemo`, `talknet_pitch.nemo` and `talknet_spect.nemo` in `conf/`.
- Download [the project's version of HiFi-GAN](https://github.com/SortAnon/hifi-gan) into
  `content/hifi-gan`.
- Put the training data in `content/mario-voice-dataset/`:
  - `mario-dataset.zip`: the WAV files from `data/training`, not inside a folder
  - `train_dataset.txt` and `val_dataset.txt`: the lines of `data/transcriptions.txt`, split into a
    training list and a smaller validation list

All paths are set in `configure_paths.py`, relative to this folder, so you don't need to change them.

Run the scripts from this folder, for example `python dataset_processing.py`.

## Steps

| Step | Script | Makes |
|---|---|---|
| 1. Prepare the data | `dataset_processing.py` | 22,050 Hz clips and `.json` lists |
| 2. Measure timing and pitch | `phoneme_pitch_extract.py`, or `run.sh` on a SLURM cluster | `durations.pt`, `f0s.pt`, `f0_info.json` |
| 3. Train three models | `train_duration_predictor.py`, `train_pitch_predictor.py`, `train_spectrogram_generator.py` | The TalkNet models |
| 4. Make the training spectrograms | `generate_spectrogram.py` | One `.npy` file per clip in `content/hifi-gan/wavs` |
| 5. Copy them for DiffWave | No script, see below | `data/training/1.wav.spec.npy` and so on |
| 6. Train HiFi-GAN | No script, see below | The audio model the TalkNet app needs |
| 7. Package the models | `model_packing.py` | A zip file for the TalkNet app |
| 8. Convert the test clips | No script, see below | A spectrogram for each test clip |

To train DiffWave you only need steps 1 to 5. Steps 6 to 8 are for converting new speech.

**Step 5.** DiffWave looks for `1.wav.spec.npy`, not `1.npy`. Run this from the main folder of the repo. It
copies the files, because step 6 needs the original names:

```
for f in talknet/content/hifi-gan/wavs/*.npy; do cp "$f" "data/training/$(basename "$f" .npy).wav.spec.npy"; done
```

**Step 6.** Use step 8 of the notebook. It downloads about 1 GB of starting files. Save the result in
`voice_sample/mario/HiFiGAN`. Step 7 needs `g_00000000` and `config.json` from there.

**Step 7.** `model_packing.py` keeps the trained models. To delete them after packaging and free about 2 GB, set
`delete_checkpoints = True`.

**Step 8.** Get the app from [Controllable TalkNet](https://github.com/SortAnon/ControllableTalkNet). Load the zip file in it as a custom model and convert each clip from
`data/test_dataset/wavs`. The app only gives you audio. To keep the spectrogram, add this line to `controllable_talknet.py`, just above
`audio, audio_torch = voc.vocode(spect)`:

```python
np.save("spectrogram.npy", spect.detach().cpu().numpy())
```

After each clip, move that file to `data/test_dataset/<clip name>.wav.spec.npy`, because the next clip
overwrites it. This line was added while writing this guide and has not been tested.

## Licenses

- The scripts are adapted from Controllable TalkNet and are under the GNU AGPL, version 3 or later. See
  [LICENSE](LICENSE).
- The files in `conf/` are unchanged copies from
  [NVIDIA NeMo 1.0.0](https://github.com/NVIDIA/NeMo/tree/v1.0.0/examples/tts/conf), under the Apache
  License 2.0. See [conf/LICENSE](conf/LICENSE).
