# Making the spectrograms with TalkNet

This project uses [Controllable TalkNet](https://github.com/SortAnon/ControllableTalkNet), which copies the
timing and pitch of a speech clip. Its code is not included here. This page lists what to change to use it
with this project. Set it up in its own environment with Python 3.8, following its README. Don't install it
together with DiffWave.

## Training clips

Use `TalkNet_Training_Offline.ipynb` from that project, with these changes:

1. **Add the config files.** The notebook reads three files from a `conf` folder next to it, but the
   project doesn't include them. Copy `talknet-durs.yaml`, `talknet-pitch.yaml` and `talknet-spect.yaml`
   from [NeMo 1.0.0](https://github.com/NVIDIA/NeMo/tree/v1.0.0/examples/tts/conf). Newer NeMo versions
   use different setting names.
2. **Set your paths in step 1.** Put the WAV files from `data/training` in a zip file. Split
   `data/transcriptions.txt` into a training list and a validation list.
3. **Run steps 1 to 7.** They train the duration, pitch and spectrogram models. Step 7 saves one `.npy`
   spectrogram per clip in `_training_data/wavs`. The notebook makes these for its own audio model,
   HiFi-GAN. Here they train DiffWave instead.
4. **Rename the spectrograms.** DiffWave looks for `1.wav.spec.npy`, not `1.npy`. Run this once in
   `_training_data/wavs`, then move the files to `data/training`:

   ```
   for f in *.npy; do mv -- "$f" "${f%.npy}.wav.spec.npy"; done
   ```

## Test clips

1. **Package the model** with the notebook's steps 8 and 9. The TalkNet app needs the HiFi-GAN model from
   step 8, even though DiffWave makes the final audio. Set `delete_checkpoints = False` in step 9, or it
   deletes your trained models after packaging them.
2. **Make the app save its spectrogram.** It only gives you audio. In `controllable_talknet.py`, add this
   line just above `audio, audio_torch = voc.vocode(spect)`:

   ```python
   np.save("spectrogram.npy", spect.detach().cpu().numpy())
   ```

3. **Convert the clips.** Load the package in the app as a custom model, and convert each clip from
   `data/test_dataset/wavs`. After each one, move `spectrogram.npy` to
   `data/test_dataset/<clip name>.wav.spec.npy`, because the next clip overwrites it.

Every spectrogram, for training and testing, should have the shape `(1, 80, frames)`.

## Running it as scripts on a server

The original project ran the notebook's steps as separate Python scripts on a SLURM cluster. The training
settings stayed the same as the notebook's: 20 epochs for duration, 50 for pitch and 200 for the
spectrogram model. To do the same, change these things:

- **Shared settings:** notebook cells share variables, but scripts don't. Every script must set
  `output_dir`, and `generate_spectrogram` also needs the two file lists.
- **Paths:** use full paths for the clips, lists and output, because a job may start in another folder.
- **Notebook commands:** replace `!unzip` and `!tar` with Python's `zipfile` and `shutil`, and
  `tqdm.notebook` with `tqdm`.
- **Pretrained models:** step 1 downloads them. If you skip it, download the three `.nemo` files yourself
  and point `warmstart_path` to them.
