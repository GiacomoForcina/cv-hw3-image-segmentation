"""Record the exact software versions used (results/environment.json).
Usage: python src/env_info.py"""
import platform

import cv2
import joblib
import numpy
import pandas
import scipy
import skimage
import sklearn

from common import RESULTS_DIR, save_json

info = {"python": platform.python_version(), "os": platform.platform(), "numpy": numpy.__version__,
        "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "scikit-image": skimage.__version__,
        "opencv-python": cv2.__version__, "pandas": pandas.__version__, "joblib": joblib.__version__}
save_json(info, RESULTS_DIR / "environment.json")
for k, v in info.items():
    print(f"{k:14s} {v}")
