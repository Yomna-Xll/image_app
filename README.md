# Image Processing Web Application

## Install and run
Needs Python 3.10 or newer.

    pip install -r requirements.txt
    python -m streamlit run app.py

Then open http://localhost:8501

## Files
- `app.py`: the page (upload, choices, sliders, download)
- `filters.py`: the algorithms, one function each

Images larger than 1000 px are resized first to keep processing fast.
