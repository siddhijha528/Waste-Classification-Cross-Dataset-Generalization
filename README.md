# Cross-Dataset Generalization Challenges in Waste Image Classification Under Real-World Variations

**Authors:** Siddhi Jha, Pooja Gupta  
**Department:** Data Science and Engineering  
**Institution:** Manipal University Jaipur, Jaipur, India

## 1. Project Overview

This repository contains the implementation and experimental evaluation of deep learning-based waste image classification models using the TrashNet and RealWaste datasets.

The study investigates cross-dataset generalization by training models on TrashNet and evaluating their performance on the external RealWaste dataset without target-domain training or adaptation.

Two CNN architectures are evaluated:

- MobileNetV2 with ImageNet-based transfer learning and fine-tuning.
- Custom Convolutional Neural Network (Custom CNN).

## 2. Datasets

**TrashNet:** Used as the source dataset for model training, validation, and testing. It contains six categories: cardboard, glass, metal, paper, plastic, and trash.

**RealWaste:** Used for external evaluation. The evaluation considers five categories shared with TrashNet: cardboard, glass, metal, paper, and plastic.

A total of 3,092 RealWaste images were evaluated.

Dataset sources:

- TrashNet: https://github.com/garythung/trashnet
- RealWaste: https://doi.org/10.24432/C5SS4G

The datasets are not included in this repository and must be obtained from their respective sources.

## 3. Models

### MobileNetV2
- ImageNet-pretrained backbone.
- Global Average Pooling.
- Dropout regularization.
- Six-class softmax output.
- Frozen-backbone training followed by partial fine-tuning.

### Custom CNN
- Four convolutional blocks.
- Batch normalization and ReLU activation.
- Max pooling and dropout.
- Global Average Pooling.
- Fully connected classification layer.
- Six-class softmax output.

## 4. Experimental Setup

- Input image size: 224 × 224 pixels.
- Batch size: 32.
- Dataset split: 70% training, 15% validation, and 15% testing for TrashNet.
- Random seed: 42.
- Framework: TensorFlow 2.22.0.
- Evaluation: Held-out TrashNet test set and external RealWaste dataset.

The RealWaste evaluation uses the five categories shared between the datasets. The models retain their six-class output layer, and unsupported trash predictions are counted as incorrect in overall accuracy.

## 5. Experimental Results

| Model | TrashNet Accuracy | RealWaste Accuracy |
|---|---:|---:|
| MobileNetV2 | 86.58% | 48.12% |
| Custom CNN | 23.68% | 16.27% |

MobileNetV2 achieved stronger classification performance than the Custom CNN on both datasets. Its accuracy decreased by 38.46 percentage points during external evaluation, highlighting the challenges of cross-dataset generalization.

## 6. Repository Structure

```text
Waste-Classification-Cross-Dataset-Generalization/
│
├── notebooks/
│   ├── Waste_Classification_VSCode.ipynb
│   └── README.md
│
└── README.md
```

## 7. How to Run

1. Clone or download this repository.
2. Download the TrashNet and RealWaste datasets from their respective sources.
3. Open `notebooks/Waste_Classification_VSCode.ipynb` in Jupyter Notebook or Visual Studio Code.
4. Configure the dataset and output directory paths according to your local environment.
5. Install the required Python dependencies.
6. Execute the notebook cells in sequence.

The notebook uses local dataset and output paths that may need to be modified before execution on another system.

## 8. Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- Weighted F1-score
- Confusion matrices
- Class-wise classification performance

## 9. Reproducibility

A fixed random seed of 42 was used for Python, NumPy, and TensorFlow. Training histories and model checkpoints were recorded during experimentation.

The reported results represent a single experimental run. Multiple independent runs and statistical significance tests were not performed.

## 10. License

No separate license has been specified for this repository. Please contact the repository authors regarding reuse of the implementation.

## 11. Citation

If you use this implementation in your research, please cite the associated research paper after its publication.
