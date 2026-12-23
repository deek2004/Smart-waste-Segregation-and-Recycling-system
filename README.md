# Smart Waste Segregation and Recycling System

A Streamlit app that classifies waste images with a TensorFlow model and helps users dispose of each item correctly.

## What it does

1. Accepts an uploaded image or a camera photo.
2. Classifies waste as organic, plastic, paper or metal, with confidence scores for every class.
3. Shows a recyclability score, a disposal guide and recycling facts for the result.
4. Tracks scans in an analytics tab with an environmental impact summary.

## Tech stack

Python, Streamlit, TensorFlow, NumPy, Pillow and Matplotlib. The trained model is loaded from the models folder.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author

Deepak K S, Bengaluru. Computer Science graduate in Artificial Intelligence and Machine Learning, class of 2026.
