import streamlit as st
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from pathlib import Path

# =========================
# CONFIG
# =========================
BASE_MODEL = "runwayml/stable-diffusion-v1-5"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# =========================
# PAGE UI
# =========================
st.set_page_config(
    page_title="Stable Diffusion Generator",
    layout="wide"
)

st.title("🚀 Stable Diffusion Image Generator")
st.markdown("Generate high-quality images with better prompt accuracy")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        safety_checker=None
    )

    # Better scheduler for improved results
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config
    )

    return pipe.to("cuda")

pipe = load_model()

# =========================
# SIDEBAR SETTINGS
# =========================
st.sidebar.header("⚙ Generation Settings")

steps = st.sidebar.slider(
    "Steps (Higher = Better Quality)",
    20,
    60,
    35
)

guidance = st.sidebar.slider(
    "Guidance Scale (Higher = More Accurate)",
    1.0,
    15.0,
    9.0
)

seed = st.sidebar.number_input(
    "Seed",
    value=42
)

width = st.sidebar.selectbox(
    "Image Width",
    [512, 640, 768],
    index=0
)

height = st.sidebar.selectbox(
    "Image Height",
    [512, 640, 768],
    index=0
)

# =========================
# PROMPT INPUT
# =========================
prompt = st.text_area(
    "Enter Prompt",
    "A ultra realistic futuristic Indian city with flying cars, tall skyscrapers, neon lights, cinematic lighting, sharp focus, highly detailed, 8k",
    height=150
)

negative_prompt = st.text_area(
    "Negative Prompt",
    "blurry, low quality, bad anatomy, extra fingers, duplicate, distorted face, watermark, logo, text",
    height=100
)

# =========================
# GENERATE BUTTON
# =========================
if st.button("🎨 Generate Image"):

    with st.spinner("Generating image... Please wait"):

        generator = torch.Generator("cuda").manual_seed(
            int(seed)
        )

        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=width,
            height=height,
            generator=generator
        ).images[0]

        output_path = OUTPUT_DIR / "web_output.png"
        image.save(output_path)

        st.success("✅ Image generated successfully!")

        st.image(
            image,
            caption="Generated Image",
            use_container_width=True
        )

        with open(output_path, "rb") as file:
            st.download_button(
                label="⬇ Download Image",
                data=file,
                file_name="generated_image.png",
                mime="image/png"
            )