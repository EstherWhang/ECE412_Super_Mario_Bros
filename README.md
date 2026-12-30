# Super Mario Bros Voice Converter

A team project by Esther Whang, Jiyoon Pyo and Jinwook Lee for the Speech and Audio Processing Course at the Cooper Union (Fall 2022).

We were inspired by online commentary around the Super Mario Brothers movie, which had generated some controversy for their casting of Chris Pratt over the original voice actor. The project utilizes TalkNet to generate the mel spectrograms and DiffWave as the vocoder.

I revisited this repository as a part of a Claude-assisted cleanup of my past projects. The scripts are largely unedited, mainly removing filepaths and personal information. Claude also provided the setup instructions for TalkNet and Diffwave (README.MD and the TALKNET.MD). 

Note that the full pipeline has not been checked after the edits -- there is a chance that aspects of this project rely on packages or models that are no longer supported (We had issues with the TalkNet setup even as early as 2022). This repository is intended more to serve as a reference and thus has minimal changes from the original implementation. I may return to this project later to use another PyTorch implementation of DiffWave (https://github.com/philsyn/DiffWave-Vocoder) but for now this repository is for reference.

## Installation

You need an NVIDIA GPU and two separate Python environments:

- **DiffWave and the scripts in this folder:** Python 3.9 to 3.13. Follow the steps below.
- **TalkNet:** Python 3.8, on Linux (or WSL on Windows). See [talknet/TALKNET.md](talknet/TALKNET.md).

To set up DiffWave (this setup does not support RTX 50 cards):

1. Outside this repo, get DiffWave at the fall 2022 version:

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

   - In `src/diffwave/params.py`, because DiffWave skips clips shorter than this many frames (it was 62):

     ```python
     crop_mel_frames=32,
     ```

3. From the main folder of this repo, create the conda environment and install DiffWave in it. Replace the
   path with your DiffWave folder:

   ```
   conda env create -f environment.yml
   conda activate mario-diffwave
   pip install -e path/to/diffwave
   ```

   If a newer package breaks something, [tested-versions.yml](tested-versions.yml) lists the versions that worked.

**Without conda:** replace step 3 with these commands, run in the DiffWave folder. The first one is only for
Windows, where the default torch can't use the GPU. Newer torch versions don't work with DiffWave.

```
pip install "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu126
pip install -e . "torch<2.9" "torchaudio<2.9" tensorboard soundfile librosa matplotlib
```

## Running the pipeline

A speech clip goes through two models. TalkNet turns it into a mel spectrogram in Mario's voice, and
DiffWave turns that spectrogram into audio. Run every command below from the main folder of this repo, in
the DiffWave environment. On Windows, use Git Bash.

### 1. Add the audio

The clips are copyrighted, so they are not in this repo. Create these folders and add your own:

| Folder | What goes in it |
|---|---|
| `data/training` | Clips of the target voice, such as `1.wav` (mono WAV, 22,050 Hz). Step 3 adds their spectrograms. |
| `data/test_dataset/wavs_before_sampling` | Speech clips to convert, at any sample rate. |
| `data/test_dataset/wavs` | Leave empty. Step 2 fills it. |

`data/transcriptions.txt` has the words spoken in each of the original training clips, which TalkNet needs.
For your own clips, replace it with a list in the same format: `wavs/1.wav|The words in the clip.`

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

DiffWave keeps every model it saves, about 32 MB each time it goes through the clips. With 326 clips, the
full run needs up to about 160 GB. You can delete older `weights-<step>.pt` files while it runs, but keep the
newest one and `weights.pt`.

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

## License

The code in this repo is under the [MIT License](LICENSE), except the `talknet` folder. That folder contains
code adapted from other projects, under their own licenses. See
[talknet/TALKNET.md](talknet/TALKNET.md#licenses).

DiffWave is not included in this repo. It is made by LMNT and is under the Apache License 2.0.
