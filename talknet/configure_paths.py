# Adapted from the training notebook in Controllable TalkNet: https://github.com/SortAnon/ControllableTalkNet
# Turned into a script by Jiyoon Pyo in 2022. Paths moved to configure_paths.py on 2026-12-29.
# License: GNU AGPL version 3 or later, without any warranty. See LICENSE in this folder.

import os

# The other scripts read their paths from here.
default_path = os.path.dirname(os.path.abspath(__file__))
dataset = default_path + "/content/mario-voice-dataset/mario-dataset.zip"
train_filelist = default_path + "/content/mario-voice-dataset/train_dataset.txt"
val_filelist = default_path + "/content/mario-voice-dataset/val_dataset.txt"
output_dir = default_path + "/voice_sample/mario"

assert os.path.exists(dataset), "Cannot find dataset"
assert os.path.exists(train_filelist), "Cannot find training filelist"
assert os.path.exists(val_filelist), "Cannot find validation filelist"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("OK")
