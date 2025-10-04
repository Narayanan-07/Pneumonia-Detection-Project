# 🫁 Pneumonia Detection from Chest X-Ray Images

This project implements a deep learning solution for automated pneumonia detection from chest X-ray images using a fine-tuned EfficientNetB0 model with TensorFlow/Keras. It includes a complete training pipeline and a user-friendly web application for real-time predictions.

---

##  Demo
![Streamlit App Demo](reports/figures/streamlit_demo.png) 
*A screenshot of the Streamlit application classifying a chest X-ray image in real-time.*

---

## Key Features
- **High-Performance Model:** Achieves **92.2% accuracy** and **96.9% recall** on the test set using a fine-tuned EfficientNetB0.
- **Advanced Techniques:** Implements transfer learning, data augmentation, and class weighting to handle data imbalance.
- **Interactive Web App:** A clean, professional UI built with Streamlit for easy, real-time predictions.
- **Comprehensive Analysis:** Includes a full Jupyter Notebook for reproducible training and in-depth performance evaluation.

---

## Getting Started

Follow these instructions to get a copy of the project up and running on your local machine.

### Prerequisites
- Python 3.8+
- An environment manager (like `venv` or `conda`)
- Git

### Installation & Setup

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/Narayanan-07/Pneumonia-Detection-Project
    cd Pneumonia-Detection-Project
    ```

2.  **Create a Virtual Environment:**
    ```bash
    python -m venv venv
    venv\Scripts\activate  # On Windows
    # source venv/bin/activate  # On macOS/Linux
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the Dataset:**
    - Download the "Chest X-Ray Images (Pneumonia)" dataset from [this Kaggle page](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
    - Unzip the file and place the `chest_xray` folder inside the `data/` directory. The final path should look like: `Pneumonia-Detection-Project/data/chest_xray/`.

5.  **Download the Trained Model:**
    - For this project, the trained model (`best_pneumonia_model.pth` or similar) is included in the `.zip` submission for grading.
    - Place the `.pth` file inside the `models/` directory.

---

## Usage

### Running the Web Application
To start the interactive Streamlit application, run the following command from the project's root directory:
```bash
streamlit run src/app.py