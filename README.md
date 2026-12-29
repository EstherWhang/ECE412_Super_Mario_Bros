# Super Mario Bros Voice Converter

A team project by Esther Whang, Jiyoon Pyo and Jinwook Lee.

## Installation

Training needs an NVIDIA GPU and Python 3.9 to 3.13.

1. Get DiffWave at the fall 2022 version:

   ```
   git clone https://github.com/lmnt-com/diffwave
   cd diffwave
   git checkout 7d1f255
   ```

2. Change two lines in DiffWave:
   - In `src/diffwave/dataset.py`, because TalkNet's spectrograms have an extra dimension:

     ```python
     spectrogram = np.load(spec_filename).squeeze()
     ```

   - In `src/diffwave/params.py`, because DiffWave skips clips shorter than this many frames:

     ```python
     crop_mel_frames=32,
     ```

3. On Windows only, install the GPU version of torch, because the default one can't use the GPU:

   ```
   pip install "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu126
   ```

4. Install DiffWave and the packages the scripts use. Newer torch versions don't work with DiffWave:

   ```
   pip install -e . "torch<2.9" "torchaudio<2.9" tensorboard soundfile librosa matplotlib
   ```

## Running the pipeline

A speech clip goes through two models. TalkNet turns it into a mel spectrogram in Mario's voice, and
DiffWave turns that spectrogram into audio. Run every command from the main folder of this repo. On
Windows, use Git Bash.

### 1. Add the audio

The clips are copyrighted, so they are not in this repo. Create these folders and add your own:

| Folder | What goes in it |
|---|---|
| `data/training` | Clips of the target voice (mono WAV, 22,050 Hz), each with its spectrogram from TalkNet. `1.wav` needs `1.wav.spec.npy` next to it. |
| `data/test_dataset/wavs_before_sampling` | Speech clips to convert, at any sample rate. |
| `data/test_dataset/wavs` | Leave empty. Step 2 fills it. |

`data/transcriptions.txt` has the words spoken in each of the original training clips.

### 2. Resample the test clips

```
python convert_sample_rate.py
```

This saves 22,050 Hz copies in `data/test_dataset/wavs`.

### 3. Make the spectrograms with TalkNet

Follow [talknet/TALKNET.md](talknet/TALKNET.md). When you finish, you should have:

- a spectrogram next to every training clip, such as `data/training/1.wav.spec.npy`
- a spectrogram for every test clip, such as `data/test_dataset/mario2.wav.spec.npy`

### 4. Train DiffWave

Try a short run first, then the full one:

```
bash train.sh 100
bash train.sh
```

The full run is 100,000 steps. Models are saved in `models/`, and everything printed is saved in
`logs/`. If a run stops, the same command continues from the last saved model. If the GPU runs out of
memory, lower `batch_size` in DiffWave's `params.py`.

### 5. Turn a spectrogram into audio

```
mkdir -p outputs
python -m diffwave.inference models --fast --spectrogram_path data/test_dataset/mario2.wav.spec.npy --output outputs/mario2.wav
```

Replace `mario2` with the name of your clip. To use an earlier model, replace `models` with its file,
such as `models/weights-1000.pt`.

### 6. Make the plots (optional)

```
python generate_plots.py
```

This remakes the images in `presentation_images/`. It needs the original project's audio, so it won't
run with only your own clips.
