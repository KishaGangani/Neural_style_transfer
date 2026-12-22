# STYLEFORGE AI — AdaIN Neural Style Transfer

A PyTorch Adaptive Instance Normalization (AdaIN) Neural Style Transfer web application built with **NeuralArt / StyleForge AI**.

## Live App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://kishagangani-neural-style-transfer-streamlit-app-txsk9g.streamlit.app/)

🚀 **Live Demo:** https://kishagangani-neural-style-transfer-streamlit-app-txsk9g.streamlit.app/

## Features

- Upload any **Content Source** image (`png`, `jpg`, `jpeg`)
- Upload any **Style Reference** image (`png`, `jpg`, `jpeg`)
- Adjust **Style Strength (`alpha`)** from `0.0` to `1.0`
- One-click **Transfer Style** using custom-trained AdaIN VGG encoder/decoder weights
- Preview and download the stylized result

## Project Structure

- `streamlit_app.py` — Streamlit web application (ready for Streamlit Community Cloud)
- `app.py` — Original Flask web application (unchanged)
- `train.py` — Model training script (unchanged)
- `utils/models.py` — `VGGEncoder` and `Decoder` architecture
- `utils/utils.py` — AdaIN and preprocessing utilities
- `templates/index.html` — Original Flask UI template
- `vgg_normalized.pth` — Normalized VGG-19 encoder weights
- `experiments/big_dataset/decoder_5.pth` — Trained AdaIN decoder weights
- `requirements.txt` — CPU-only PyTorch & Streamlit dependencies for cloud deployment
- `.streamlit/config.toml` — Streamlit dark theme and server configuration

## Run Locally (Streamlit)

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Run Locally (Original Flask App)

```bash
python app.py
```
