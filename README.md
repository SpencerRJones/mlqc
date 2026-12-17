## The Machine Learning Quality Control Algorithm (MLQC) for Passive Microwave Satellite Sensors

This repo contains the Neural Network quality control algoirthm described in S. R. Jones, P. J. Brown and C. D. Kummerow, "Neural Network Model Tree Prediction for Passive Microwave Sensor Quality Control," in IEEE Transactions on Geoscience and Remote Sensing, vol. 64, pp. 5301912-5301912, 2026, Art no. 5301912, doi: 10.1109/TGRS.2026.3712052. Further information, including the theoretical basis of the algorithm, are described there and in the documentation found in `docs`.



### Getting Started
Install the repo:
```
git clone https://github.com/SpencerRJones/mlqc.git
conda env create -f environment.yml
pip install -e .
```
Run the prepackaged, pretrained SSMIS algorithm using:
```python
from mlqc import QualityControl
flags = QualityControl(
    sensor='SSMIS',
    satellite='F17',
    files = list(filename1, filename2, ...),
    error_threshold = 4.,
    verbose=True,
    return_error=False
    )
```

