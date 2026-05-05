import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path

BASE_MODEL = "runwayml/stable-diffusion-v1-5"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading model...")

pipe = StableDiffusionPipeline.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    safety_checker=None
)

pipe = pipe.to("cuda")

prompt = "professional Indian AI engineer working in futuristic office, cinematic lighting, ultra realistic"

negative_prompt = "blurry, low quality, distorted"

generator = torch.Generator("cuda").manual_seed(42)

print("Generating image...")

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=generator
).images[0]

image.save(OUTPUT_DIR / "generated_image.png")

print("Image saved successfully")