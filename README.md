# README.md

## AI Image Generator using Stable Diffusion

### Project Overview

This project is a text-to-image generation application built using Stable Diffusion models. It allows users to generate AI images from text prompts through a Streamlit web interface.

### Features

* Text-to-image generation
* Negative prompts
* Adjustable image dimensions
* Guidance scale control
* Download generated images
* CUDA GPU acceleration

### Tech Stack

* Python
* PyTorch
* Streamlit
* Hugging Face Diffusers
* Stable Diffusion v1.5 / SDXL
* CUDA

### Project Structure

sd-lora-app/
├── app/
│   ├── generate.py
│   ├── streamlit_app.py
├── outputs/
├── models/
├── lora/
├── requirements.txt

### Installation

1. Create virtual environment
2. Install requirements
3. Run Streamlit app

### Run Command

python -m streamlit run app/streamlit_app.py

### Future Improvements

* LoRA Fine Tuning
* ControlNet
* Image-to-Image

---

README.txt

AI IMAGE GENERATOR PROJECT

This project generates AI images using Stable Diffusion models based on user prompts.

Users can input prompts, adjust settings, generate images, and download outputs.

Built With:
Python
PyTorch
Streamlit
Stable Diffusion
Hugging Face Diffusers
CUDA

Output:
AI generated images saved in outputs folder.

Future Scope:
LoRA
ControlNet
Advanced customization
