# Fish Classifier & Length Measurer

Given a photo of a fish, this project:

1. Identifies the species with a fine-tuned ResNet18 classifier (14 species).
2. Segments the fish with a trained U-Net (ResNet34 encoder).
3. Measures its length in pixels, from the leftmost to the rightmost point of the mask.

Species: bream, brook trout, brown trout, cod, eel, garfish, herring, lake trout, mackerel, perch, pike, rainbow trout, roach, sturgeon.

If there's a Danish coin next to the fish, we can also estimate the fish length in cm. We use DINOv3 and SigLIP2 to identify the coin, Segment Anything (SAM) to find its outline and OpenCV to measure its diameter in pixels.

Supported coins include 50 øre, 1 kr, 2 kr, 5 kr, 10 kr and 20 kr.

## Datasets
[fish_split](https://drive.google.com/file/d/160dQoUxzsEaHC2SxAwSfg9BjK1X6uJvZ/view?usp=sharing) (goes in the classifier folder)

[fish-dataset-segmented](https://drive.google.com/file/d/1CrckiLTX6Ol1aLMNGTwgok5A6A_rG_0S/view?usp=sharing) (goes in the segmentation folder)

[coins.zip](https://drive.google.com/file/d/19ETHGLmnuYwIfS25q23IPpFfjvql4gDB/view?usp=sharing) (extract the `coins` folder into `coins/classifier/`)

We used photos from [CIS](https://zenodo.org/records/11156074), [World Coins](https://www.kaggle.com/datasets/wanderdust/coin-images) and coin dealers. [train.csv](coins/classifier/coins/train.csv) and [test.csv](coins/classifier/coins/test.csv) list the filenames, labels and sources.

## Setup

```
pip install -r requirements.txt
```

For GPU training, install `torch` and `torchvision` from [pytorch.org](https://pytorch.org) first, then run the command above.

For coin recognition and fish length in cm, also run the following command.

```
pip install -r coins/requirements.txt
```

## Dataset layout

**Classifier** (`fish_split/`):
```
fish_split/
├── train/
│   ├── bream/        # one folder per species
│   └── ...
└── test/
    ├── bream/
    └── ...
```

**Segmentation** (`fish-dataset-segmented/`):
```
fish-dataset-segmented/
├── bream/
│   ├── images/
│   └── masks/        # same filenames as the images
└── ...
```

**Coin classifier** (`coins/classifier/coins/`)
```
coins/classifier/coins/
├── train.csv
├── test.csv
├── train/
│   ├── 50_ore/       # one folder per coin value
│   └── ...
└── test/
    ├── 50_ore/
    └── ...
```

## Training



Train the classifier:

```
cd classifier
python main.py
```
Saves the best model to `checkpoint/best_classifier.pth`.

Train the segmentation model :
```
cd segmentation
python main.py
```
Saves the best model to `checkpoint/best_segmentation.pth`.

Settings such as epochs, batch size, learning rate and dataset paths are at the top of each script.

To retrain the coin classifiers, download [dinov3_pretrained.safetensors](https://drive.google.com/file/d/1Co9nAgSylGRNBjTK78yQv_5ZupTN-MIt/view?usp=sharing) and put it next to [coins.safetensors](https://drive.google.com/file/d/1nmP8STAIe1IQM0xrq4xjEJ8zE_VEuEpL/view?usp=drive_link) in `coins/classifier/checkpoint/`.

Run these commands from the project folder.

```
python coins/classifier/main.py
python coins/evaluate.py --retrained
```

We fine-tuned the last four blocks, final normalization layer and classifier of DINOv3. For SigLIP2 we only trained the classifier. We used the pretrained SAM model for segmentation.

The first command saves the updated weights to `coins/classifier/checkpoint/retrained/`. The second tests them.

## Predicting on one image

Open `test_segmenter_classifier.py` and edit the settings at the top:

```python
IMAGE_PATH = "herring.jpg"
CLASSIFIER_PATH = "classifier/checkpoint/best_classifier.pth"
SEGMENTER_PATH = "segmentation/checkpoint/best_segmentation.pth"
TOP_K = 5
```

Then run:
```
python test_segmenter_classifier.py
```

It prints the top predicted species and the fish length in pixels, and shows the original image, the mask and an overlay.

### You can download the models trained by us and test directly

#### [best_classifier.pth](https://drive.google.com/file/d/1cgj4TdbXfpJHQF_aGk368koAcgbW3l3A/view?usp=sharing) (put it in classifier/checkpoint),
#### [best_segmentation.pth](https://drive.google.com/file/d/1D5tPvE_Y6-4oOwXoWko2FGlWymRNoNrS/view?usp=sharing) (put it in segmentation/checkpoint)

For the coin, download these two files as well.

#### [coins.safetensors](https://drive.google.com/file/d/1nmP8STAIe1IQM0xrq4xjEJ8zE_VEuEpL/view?usp=drive_link) (put it in coins/classifier/checkpoint)
#### [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) (put it in coins/segmentation/checkpoint)

### Measuring a fish in cm

Lay the fish horizontally and place one Danish coin next to it on the same flat surface. Take a photo from above with the whole fish and coin visible. Run this from the project folder.

```
python measure_fish.py photo.jpg
```

It uses the known diameter of the coin to convert the fish length from pixels to cm. It prints both measurements, the fish species, the coin value and the confidence for each prediction. If the coin confidence is below 70%, check the coin value before using the estimate.

### Test the classifier separately
```
cd classifier
python test_classifier.py
```
### Test the segmenter separately
```
cd segmentation
python test_segmenter.py
```

### Test on one coin

Run this from the project folder.

```
python coins/test_segmenter_classifier.py coin.jpg --output measured.png
```

It prints the coin value, confidence and average width in pixels. It also draws the outline and diameter on `measured.png`.

### Evaluate the coin classifiers on the test set

```
python coins/evaluate.py
```

We correctly identified the coin in 124 of the 142 test photos (87.3%) and measured its width in 140. We also used these photos during development. See [results.csv](coins/results.csv) for each prediction.

### The datasets that were used (at least 1 class from each)

#### https://www.kaggle.com/datasets/markdaniellampa/fish-dataset
#### https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset?resource=download
#### https://www.kaggle.com/datasets/jorritvenema/affine
#### https://universe.roboflow.com/stetler/fish-species-identification-4o4ae/dataset/9
#### https://metadata.nmdc.no/metadata-api/landingpage/01d102345aef4639f063a13ea20cd3f3
#### https://alzayats.github.io/DeepFish/
#### https://huggingface.co/datasets/vapaau/autofish



