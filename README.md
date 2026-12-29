# Super Mario Bros Voice Converter

## Installation

Training needs an NVIDIA GPU and Python 3.9 to 3.13.

1. Get DiffWave at the fall 2022 version:

   ```
   git clone https://github.com/lmnt-com/diffwave
   cd diffwave
   git checkout 7d1f255
   ```

2. TalkNet's spectrograms have an extra dimension that DiffWave can't train on. Change this line in
   `src/diffwave/dataset.py`:

   ```python
   spectrogram = np.load(spec_filename).squeeze()
   ```

3. On Windows only, install the GPU version of torch, because the default one can't use the GPU:

   ```
   pip install "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu126
   ```

4. Install DiffWave. Newer torch versions don't work with it:

   ```
   pip install -e . "torch<2.9" "torchaudio<2.9" tensorboard soundfile
   ```
