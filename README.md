# Skin-Cancer-and-Pneumonia-Prediction
This repository contains a collection of deep learning models for medical image analysis, focusing on the detection and classification of two specific conditions: skin cancer and pneumonia.

The project is structured into two main parts, each addressing a different medical imaging task. The models are built using Python and the TensorFlow/Keras deep learning framework.

1. Skin Cancer Disease Prediction

    This section of the project focuses on classifying skin lesions into nine different categories. It utilizes a transfer learning       approach with the ResNet50 model, pre-trained on the ImageNet dataset, to leverage its powerful feature extraction capabilities.

Dataset

    The model is trained on the ISIC 9-class dataset from Kaggle, which contains a variety of skin lesion images. The dataset is          organized into training and testing directories.

Methodology

    Data Preprocessing: The images are resized to 224x224 pixels and normalized. An ImageDataGenerator is used to perform data            augmentation (rescaling, shearing, zooming, and horizontal flipping) on the training set to prevent overfitting.

    Model Architecture: A ResNet50 base model is used with its top layers removed (include_top=False). Custom layers, including a         Flatten layer, a Dense layer with relu activation, and a Dropout layer, are added to the frozen base model. The final Dense layer     uses a softmax activation to output probabilities for the nine classes.

    Training: The model is compiled with the Adam optimizer and categorical_crossentropy loss. It is trained for 40 epochs.

    Evaluation: The model's performance is evaluated on a separate test set. The code also generates a confusion matrix to visualize      the classification results and identify which classes the model might be confusing.

Requirements

    tensorflow

    numpy

    matplotlib

    seaborn

    scikit-learn

    A Kaggle API key (kaggle.json) to download the dataset.

2. Pneumonia Detection

This part of the project is dedicated to the binary classification of chest X-ray images to detect the presence of pneumonia. A custom Convolutional Neural Network (CNN) is built from scratch and then fine-tuned to optimize its performance.

Dataset

  The model uses the Chest X-Ray Images (Pneumonia) dataset from Kaggle, which is split into training, validation, and testing sets.

Methodology

    Data Preprocessing: Images are resized to 128x128 pixels and normalized.

    Model Architecture: A simple CNN is constructed with two Conv2D layers followed by MaxPooling2D layers. The network concludes         with Flatten, Dense, and Dropout layers. The final Dense layer uses a sigmoid activation function for binary classification.

    Hyperparameter Tuning: The project includes a loop to experiment with different Dropout rates to find the value that yields the       best test accuracy, helping to combat overfitting.

    Training: The model is compiled with the adam optimizer and binary_crossentropy loss. It is trained for 10 epochs.

    Evaluation: The best-performing model (based on the hyperparameter tuning loop) is thoroughly evaluated. Key evaluation metrics       and visualizations are generated, including:

  Test Accuracy

    ROC Curve and Area Under the Curve (AUC)

    Classification Report

    Confusion Matrix

Requirements

    tensorflow

    numpy

    matplotlib

    seaborn

    scikit-learn

    A Kaggle API key (kaggle.json) to download the dataset.
    

Run the Notebooks: Open and run the Skin_Cancer_and_Pneumonia_Prediction.ipynb notebook in a compatible environment like Google Colab or Jupyter Notebook. The notebook will automatically download the necessary datasets and run the models.
