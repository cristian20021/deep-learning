"""Train DINOv3 first, then SigLIP2."""
from train_dinov3 import train as train_dinov3
from train_siglip import train as train_siglip


if __name__ == "__main__":
    train_dinov3()
    train_siglip()
