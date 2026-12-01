# Practical Lab 3 ? Dogs and Cats Classification

## Objective

Compare a custom convolutional neural network (Vanilla CNN) trained from scratch with ImageNet-pretrained VGG16 transfer learning and fine-tuning for binary cat-versus-dog classification.

**Student:** Koushik Balne  
**Student ID:** 9087547  
**Course:** CSCN8010 ? Foundations of Machine Learning Frameworks

## Dataset and split

The original Kaggle Dogs vs Cats training archive has 25,000 labeled images. This lab follows the course notebook's fixed filename ranges and uses exactly 5,000 copied images. The original flat images remain unchanged under `data/train/`; the model pipelines use only the prepared split class folders.

| Split | Cat | Dog | Total |
|---|---:|---:|---:|
| Train | 1,000 | 1,000 | 2,000 |
| Validation | 500 | 500 | 1,000 |
| Test | 1,000 | 1,000 | 2,000 |
| **Total** | **2,500** | **2,500** | **5,000** |

Indices are 0?999 for training, 1,000?1,499 for validation, and 1,500?2,499 for test, applied to cats and dogs. Images are resized in the TensorFlow pipeline to 180 ? 180 pixels with batches of 32. VGG16 uses its ImageNet preprocessing. Source image files are not resized or altered.

## EDA summary

The selected set contains 5,000 readable JPEGs, all RGB with three channels. Original image sizes vary across 2,408 width/height pairs; width ranges from 59 to 1,050 pixels and height from 41 to 768 pixels. EDA includes representative cat/dog images, image-format and dimension summaries, and class counts by split. Each split is class-balanced.

## Models

### Vanilla CNN

The custom network uses Conv2D/MaxPooling blocks with 32, 64, and 128 filters, global average pooling, a 128-unit dense layer, dropout, and a sigmoid output. It was trained with binary cross-entropy and Adam. Early stopping and a validation-loss checkpoint selected the best model.

Checkpoint: `models/best_vanilla_cnn.keras`

### VGG16 transfer learning

VGG16 used ImageNet weights with `include_top=False`. Its convolutional base was frozen while a new binary classification head was trained for eight epochs.

- Best validation accuracy: **0.9570**
- Best validation loss: **0.1945**
- Frozen-base checkpoint: `models/best_vgg16_transfer_learning.keras`

### VGG16 fine-tuning

The three upper `block5` convolutional layers were unfrozen, earlier VGG16 layers stayed frozen, and the model was recompiled with a smaller learning rate. Fine-tuning ran for eight epochs with validation monitoring.

- Best validation accuracy: **0.9710**
- Best validation loss: **0.1551** (epoch 7)
- Checkpoint: `models/best_vgg16.keras`

## Held-out test results

Both best checkpoints were loaded and evaluated on the separate 2,000-image test split. Dog is the positive class for precision, recall, F1, and average precision.

| Model | Accuracy | Precision | Recall | F1-score | Average precision |
|---|---:|---:|---:|---:|---:|
| Vanilla CNN | 0.6975 | 0.7343 | 0.6190 | 0.6717 | 0.7727 |
| VGG16 fine-tuned | 0.9690 | 0.9786 | 0.9590 | 0.9687 | 0.9966 |

The notebook contains the actual test confusion matrices, precision?recall curves, and six actual failed predictions per model with true class, predicted class, and confidence.

## Findings, limitations, and next steps

Fine-tuned VGG16 outperformed the Vanilla CNN across the reported test metrics. Transfer learning reused ImageNet visual features; unfreezing upper layers improved validation accuracy from 0.9570 to 0.9710 and reduced validation loss from 0.1945 to 0.1551. The CNN trained faster, while VGG16 required substantially more computation. VGG16's near-perfect training accuracy with lower validation accuracy indicates some overfitting.

This is one fixed split using the prescribed 5,000-image subset rather than all 25,000 source images. Results may differ with other splits or data. Future work could compare controlled augmentation and fine-tuning settings using validation data, repeat stratified splits, and assess calibration. Keep the test set reserved for final evaluation.

## How to run

Open `Practical_Lab_3_Dogs_Cats_CNN_VGG16.ipynb` from the project root using Jupyter or VS Code with TensorFlow/Keras, NumPy, pandas, matplotlib, seaborn, Pillow, and scikit-learn installed. The notebook uses relative paths, a fixed random seed, and a project-local `.keras/` cache.

The notebook contains the model training workflow and saved checkpoints. To reproduce the original training, execute its training cells; this will retrain models. To reuse current checkpoints without retraining, run the setup/data cells and then the checkpoint-loading and final test-evaluation cells, skipping any training cells.

## Project structure

Practical_Lab_3/
- Practical_Lab_3_Dogs_Cats_CNN_VGG16.ipynb
- README.md
- models/
  - best_vanilla_cnn.keras
  - best_vgg16.keras
  - best_vgg16_transfer_learning.keras
- data/
  - train/
    - cat/
    - dog/
  - validation/
    - cat/
    - dog/
  - test/
    - cat/
    - dog/
- .keras/
  - models/
    - cached ImageNet VGG16 weights

The original flat JPG source files are preserved and were not used directly in the prescribed pipeline.
