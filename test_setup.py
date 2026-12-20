
import torch
import torchvision
import numpy
import pandas
import cv2
import sklearn

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("OpenCV:", cv2.__version__)
print("Scikit-learn:", sklearn.__version__)

print("Device:", "GPU" if torch.cuda.is_available() else "CPU")
print("LensRoad Environment Ready!")
