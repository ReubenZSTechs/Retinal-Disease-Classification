<a id="top"></a>

# Retinal Disease Classification using Multimodal Fusion Gate Approach
*A deep learning system for **retinopathy grade classification** and **risk of macular edema** using an **Fundus image of an eye and clinical text captions**, deployed via an **interactive streamlit demo***

<details>
<summary><strong>Table of Contents</strong></summary>

- [Demo](#demo)
- [Key Features](#key-features)
- [Model Architecture](#model-architecture)
- [Tech Stack (Requirements)](#tech-stack-requirements)
- [Initialization](#initialization)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset Instructions](#dataset-instructions)
- [Project Structure](#project-structure)
- [Process](#process)
- [Results](#results)
- [Future Work](#future-work)
- [Disclaimer](#disclaimer)
- [Contact](#contact)
- [License](#license)

</details>

---

# Demo

<p align="center">
  <img src="assets/demo.gif" alt="Streamlit Demo" width="700"><br>
  <em>Streamlit demo showcasing multimodal retinal disease classification</em>
</p>

Steps to use this demo:<br>
<ol>
    <li>Upload the fundus image of the eye and clinical text captions</li>
    <li>Click "ctrl + enter" to confirm the input</li>
    <li>Click on the "predict" button and receive the following output<br>
        - Retinopathy severity grade with the certainty of the prediction<br>
        - Risk of macular edema with the certainty of the prediction
    </li>
</ol>

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Key Features

- **Multimodal Learning**<br>Image + Text fusion learning to see whether image matters most or the caption matters most
- **Gated Fusion mechanism**<br>Learns adaptive weighting between visual and textual modalities to prevent dominance of a single input source.
- **ResNet50**<br>A frozen backbone to extract features of the image
- **Text Projection Layer**<br>A layer to extract the meaning of the captions
- **Multi-head Classification**<br>Outputs two results: Retinopathy grade and risk of macular edema
- **Streamlit Web Application**<br>A python-based library for real-time inference


<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Model Architecture
1. Fundus Image of an eye --> ResNet50 Feature Extractor
2. Clinical Caption --> Linear Text Projection Layer
3. Image and text features --> Fusion Gate Layer
4. Fused representation features --> MLP layer
5. Two output heads --> Retinopathy Grade and Risk of Macular Edema

```text
Image ──► ResNet50 ──┐
                     ├─► Fusion Gate ─► MLP ─► Grade Head
Text ──► Projection ─┘                     └─► Risk Head
```
<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Tech Stack (Requirements)
```markdown
- torch=2.9.1
- streamlit=1.52.2
- torchvision=0.24.1
- pillow=12.0.0
- transformers=4.57.3
- skorch=1.3.1
- pandas=2.3.3
- numpy=2.3.5
- seaborn=0.13.2
- matplotlib=3.10.7
- tqdm=4.67.1
- scikit-learn=1.8.0
- scipy=1.16.0
- python=3.11.14
```
```text
Notes: 
1. All requirements are provided in the requirements.txt file
2. Should users have an NVIDIA GPU that supports cuda, replace the following tech stack requirements
- torch=2.9.1+cu128
- torchvision=0.24.1+cu128
```
<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Initialization

The trained model weights are **not included in this repository** due to GitHub file size limitations.

## Download Instructions

1. Download the model weights from Google Drive:  
   👉 **[Download retinal_disease_classifier.pth](https://drive.google.com/file/d/1wWOZptBL0oCZ5gKVY9a9glhvdn_SwKKG/view?usp=sharing)**

2. After downloading, place the file in the following directory:
```text
model/
└── retinal_disease_classifier.pth
```

## Dataset Instructions

This project uses a retinal fundus dataset with clinical captions.

Due to licensing and privacy restrictions, the dataset cannot be redistributed.

### How to obtain the dataset
1. Download from: [\[Dataset Source\]](https://www.kaggle.com/datasets/mohamedabdalkader/retinal-disease-detection)
2. Place files in:
  - ```data/img/train/```
  - ```data/img/valid/```
  - ```data/img/test/```

### (Optional) How to obtain csv for notebook
1. In the ```src/tools/``` folder, run the ```dataset_collation.py``` file. Ensure that the dataset source is installed properly in the correct directory!

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div> 

---

# Installation
1. Clone the github repository using the command below in the command prompt/ terminal
```text
git clone https://github.com/ReubenZSTechs/Retinal-Disease-Classification.git
```

2. Locate the folder
```text
cd retinal-disease-classification
```

3. Install the virtual environment using the requirements.txt file
```text
pip install -r requirements.txt
```

4. Should advance users wish to use CUDA-supported NVIDIA GPU, users can delete the pytorch and torchvision installation from the ```requirements.txt``` and run the command below in the command prompt/ terminal

```text
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Usage
1. Verify whether the streamlit library is installed properly
```text
streamlit --version
```

2. If streamlit library is installed, run the following command in the command prompt
```text
streamlit run app.py
```

3. The command will bring you to the website using your default browser.

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Project Structure
```text
├── app.py
├── inference.py
├── model/
│   └── retinal_disease_classifier.pth
├── assets/
│   └── demo.gif
├── data/
│   └── csv/
│       └── directory_dataset.csv
│       └── testing.csv
│       └── training.csv
│       └── validation.csv
│   └── img/
│       └── test/
│           └── images
│           └── annotations.csv
│       └── train/
│           └── images
│           └── annotations.csv
│       └── valid/
│           └── images
│           └── annotations.csv
├── src/
│   └── model_training/
│       └── classification_model.ipynb
│   └── tools/
│       └── dataset_collation.py
├── requirements.txt
└── README.md
```

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Process
1. Use the ```dataset_collation.py``` file to generate ```directory_dataset.csv``` and the training, testing, and validation csv files.
2. Wrap all images under one DataClass and use DataLoader to load the data for the model.
3. Do an exploratory data analysis on the image data.
4. Train the model without any hyperparameter process involved.
5. Use a custom hyperparameterization process to find the best parameters.
6. Retrain the model based on the best parameters found.
7. Test the model against the testing images and evaluate performance.
8. Save the model for inferencing.

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Results
- Retinopathy grade: ROC-AUC = 1.0
- Risk of Macular Edema: ROC-AUC = 1.0
```text
Notes: All results and the training process of the model is available on classification_model.ipynb notebook (See Project Structure for location)
```

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Future Work
1. Using vision transformer backbone replace the current ResNet50
2. Model Explainability (Grad-CAM)
3. Using external libraries for faster inference
4. Mobile Application Deployment for easier and faster use, preferably using Docker

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Disclaimer
This project is for **research and educational purposes only**. It is **not a medical device** and must not be used for clinical diagnosis.

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# Contact
Name    : Reuben Zachary Susanto<br>
Contact : reuben.zachary.rz@gmail.com

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>

---

# License
Distributed under the MIT License. See ```license.txt``` for more information

<div align="right">
  <a href="#top">Back to top ⬆</a>
</div>