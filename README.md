# Fish Classifier & Length Measurer

Given a photo of a fish, this project:

1. Identifies the species with a fine-tuned ResNet18 classifier (14 species).
2. Segments the fish with a trained U-Net (ResNet34 encoder).
3. Measures its length in pixels , from the leftmost to the rightmost point of the mask.

Species: bream, brook trout, brown trout, cod, eel, garfish, herring, lake trout, mackerel, perch, pike, rainbow trout, roach, sturgeon.

## Datasets
[fish_split](https://drive.google.com/file/d/160dQoUxzsEaHC2SxAwSfg9BjK1X6uJvZ/view?usp=sharing) (goes in the classifier folder)

[fish-dataset-segmented](https://drive.google.com/file/d/1CrckiLTX6Ol1aLMNGTwgok5A6A_rG_0S/view?usp=sharing) (goes in the segmentation folder)

## Setup

```
pip install -r requirements.txt
```

For GPU training, install `torch` and `torchvision` from [pytorch.org](https://pytorch.org) first, then run the command above.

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

## Predicting on one image

Open `test_segmenter_classifier.py` and edit the settings at the top:

```python
IMAGE_PATH = "mackerel.jpg"
CLASSIFIER_PATH = "checkpoint/best_classifier.pth"
SEGMENTER_PATH = "checkpoint/best_segmentation.pth"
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
### Test the classifier separately
```
cd classifier
python test_classifier.py
```
### Test the segmenter separately
```
cd classifier
python test_segmenter.py
```

### The datasets that were used (at least 1 class from each)

#### https://www.kaggle.com/datasets/markdaniellampa/fish-dataset
#### https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset?resource=download
#### https://www.kaggle.com/datasets/jorritvenema/affine
#### https://universe.roboflow.com/stetler/fish-species-identification-4o4ae/dataset/9
#### https://metadata.nmdc.no/metadata-api/landingpage/01d102345aef4639f063a13ea20cd3f3
#### https://alzayats.github.io/DeepFish/
#### https://huggingface.co/datasets/vapaau/autofish



