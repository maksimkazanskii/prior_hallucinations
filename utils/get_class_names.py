import json
import urllib.request

url = 'https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt'
labels = urllib.request.urlopen(url).read().decode().splitlines()
imagenet_dict = {i: label for i, label in enumerate(labels)}

with open("imagenet_labels.json", "w") as f:
    json.dump(imagenet_dict, f, indent=2)