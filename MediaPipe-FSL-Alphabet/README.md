# MediaPipe-FSLR
**Filipino Sign Language Recognition using Support Vector Machines**

_A final project in AMAT 191: Introduction to Machine Learning_

## Rationale
This project aims to perform classification or recognition on 24 letters of the alphabet signed using Filipino Sign Language (FSL). Only 24 letters are considered which are in the form of static signs in FSL, omitting the letters J and Z.. The features from the image-formatted dataset will be extracted using MediaPipe Holistic, a pipeline developed by Google. Particularly, 21 hand landmarks are extracted from the images wherein each landmark is represented by its 3D coordinates (x,y,z). These landmarks are flattened to obtain the features of a single datapoint having 63 dimensions. These features will be relevant since it captures the hand shape, hand location, and palm orientation, essential in signed alphabet recognition. 

Once the features are gathered, the dataset is divided using a 80:20 train-test ratio. The training and testing is implemented using four (4) SVM models having different kernels (linear, RBF, poly, sigmoid). The performance of the models are compared by quantifying five (5) evaluation metrics: Precision, Recall, F1-score, Specificity, and Accuracy. 


## Framework
![image](https://github.com/ji-chani/MediaPipe-FSLR/assets/120572492/9a507c34-bb3d-42dc-b980-141c89f42a88)


## Setup

### Prerequisites
- Python 3.8 – 3.11 (MediaPipe does not yet support Python 3.12+)
- A working webcam (required for the live feed classifier)

### 1. Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then retry.

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install mediapipe opencv-python numpy matplotlib scikit-learn tqdm
```

Or install from the requirements file if provided:

```bash
pip install -r requirements.txt
```

### 3. Verify installation

```bash
python -c "import mediapipe, cv2, numpy, matplotlib, sklearn, tqdm; print('All packages installed successfully.')"
```

### 4. Run the project

**Notebook (feature extraction + training + evaluation)**

Launch Jupyter and open `Mediapipe_FSLimages.ipynb`:

```bash
pip install jupyter
jupyter notebook Mediapipe_FSLimages.ipynb
```

**Live webcam classifier**

The trained model (`trained_SVM_linear_24classes.sav`) and scaler (`trained_scaler24.sav`) are already included. Run the live feed from inside the notebook (see the *Classify Live Feed* section) or adapt `module_Classify_VideoFeed.py` directly.

```python
import pickle, cv2
from module_Classify_VideoFeed import HandDetector

SVM_linear = pickle.load(open('trained_SVM_linear_24classes.sav', 'rb'))
scaler     = pickle.load(open('trained_scaler24.sav', 'rb'))

cap = cv2.VideoCapture(0)
detector = HandDetector(scaler, SVM_linear, maxHands=2)
while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    hands, frame = detector.classify_hand_to_letter(frame, flipType=False)
    cv2.imshow("FSL Live Feed", frame)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
```

Press **Q** to quit.

### Dependency summary

| Package | Purpose |
|---|---|
| `mediapipe` | Hand landmark extraction |
| `opencv-python` | Image / video capture and display |
| `numpy` | Array operations |
| `matplotlib` | Plots and visualizations |
| `scikit-learn` | SVM training, scaling, evaluation metrics |
| `tqdm` | Progress bars during dataset collection |


## Important Results
![image](https://github.com/ji-chani/MediaPipe-FSL-Alphabet/assets/120572492/6e2e4cf5-9577-4215-8ae0-c998793b7a52)

![image](https://github.com/ji-chani/MediaPipe-FSL-Alphabet/assets/120572492/8d174983-a51a-4aaa-b455-2bd9c15d9ea4)

![image](https://github.com/ji-chani/MediaPipe-FSL-Alphabet/assets/120572492/d1ddd19a-502c-4988-9c32-53876b4850ed)

![image](https://github.com/ji-chani/MediaPipe-FSL-Alphabet/assets/120572492/3abd6211-47d4-4ebd-81ab-6b24f3fe84b6)
