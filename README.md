# steganalysisAI

Leveraging neural networks and AI to detect hidden messages in audio.  Using train-clean-100 from Librispeech as dataset.



\## How to run

1\. `python data\_prep.py --librispeech "PATH\\TO\\arctic\_data" --out data/arctic`

2\. Set `DATA = "data/arctic"` and `RATE = 1.0` in `steg\_copy\_maker.py`, then `python steg\_copy\_maker.py`

3\. Set `DATA = "data/arctic"`, `METHOD = "lsb\_replace"` and `FEATURES = "lsb"` in `train\_cnn.py`, then `python train\_cnn.py`



Needs Python with numpy and PyTorch (GPU version recommended), ffmpeg, and CMU ARCTIC (or a compatible dataset) extracted outside the repo.

