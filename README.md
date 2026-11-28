# steganalysisAI

Detecting hidden data in lossless speech with small 1D CNNs.

CSC 4240 project, Team 12: Drew Meketi, Edward Sirovy, Andrew Sullivan, Jackson Whitworth, Jacob Johnson.

## Required Stuff

- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/) on your systems PATH
- An NVIDIA GPU is heavily recommended (10x faster)
- Python packages: `pip install -r requirements.txt`
  - For GPU support, you should install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/), then install the rest.
- WavMark should download its pretrained model (about 10 MB) the first time it runs.

## Dataset

Download all 18 CMU ARCTIC speakers from <http://festvox.org/cmu_arctic/packed/> (files named `cmu_us_<speaker>_arctic.tar.bz2`) and extract them into one folder, outside the repo:

Mine looks like this:
```
ARCTIC/
  cmu_us_aew_arctic/wav/arctic_a0001.wav
  cmu_us_ahw_arctic/wav/...
  ... (18 speaker folders)
```

## How to run

Run everything from root in this order

```

python data_prep.py --librispeech PATH/TO/ARCTIC --out data/arctic

# ONE AT A TIME, these make stego audio copies and writes to our CSV file.
# This is not realistically doable for grading purposes due to wavmark step, we will figure something out.
python steg_copy_maker.py               # LSB replacement, a few minutes
python echo_csv.py                      # echo hiding, a few minutes
python wavmark/wavmark_copy_maker.py    # WavMark, about 2 hours on a GPU (resumes if stopped)

# 3. takes about 15 minutes to train each model (on gpu) but you can run them at the same time in other windows.
python -u train_cnn.py lsb_replace lsb 4240 | tee results/lsb_fixed.txt
python -u train_cnn.py echo wave 4240       | tee results/echo_fixed.txt
python -u train_cnn.py wavmark wave 4240    | tee results/wavmark_fixed.txt
python -u train_cnn.py all both 4240        | tee results/generalist.txt

# 4.
python -u ensemble.py | tee results/ensemble.txt

```

## Results
Seed 4240

| Model | Clean called clean | LSB caught | Echo caught | WavMark caught | Overall |
|---|---|---|---|---|---|
| LSB specialist | 98.8% | 99.1% | 0.3% | 3.5% | 66.6% |
| Echo specialist | 99.6% | 0.4% | 46.8% | 0.0% | 57.3% |
| WavMark specialist | 98.3% | 1.5% | 2.1% | 84.3% | 64.4% |
| Ensemble (any of 3) | 96.8% | 99.1% | 48.2% | 84.6% | 87.3% |
| Generalist | 81.1% | 96.4% | 96.4% | 88.6% | 87.4% |

