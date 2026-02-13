import os
import torch
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from torchvision import transforms
from diffusers import StableDiffusionInpaintPipeline
from transformers import BlipProcessor, BlipForConditionalGeneration

# Paths
IMAGE_FOLDER = "/Users/touqeer/Downloads/Paintings/testing"
OUTPUT_FOLDER = "output_inpaint"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Device config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
prompt = "a minimal pencil drawing with boats and houses"

# Load Inpainting Pipeline
pipe = StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting").to(device)
pipe.safety_checker = lambda images, **kwargs: (images, [False] * len(images))

# Load BLIP image captioning model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

# Image transforms
resize = transforms.Resize((512, 512))

# Function to create circular mask
def create_circular_mask_pil(size=(512, 512)):
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = size[0] // 2, size[1] // 2
    radius = min(size) // 3
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=255)
    return mask

# Function to generate image caption
def generate_caption(image):
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = caption_model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

# Function to save images side by side with caption
def save_side_by_side(original, masked, final, caption, filename):
    fig, axs = plt.subplots(1, 3, figsize=(15, 6))
    axs[0].imshow(original)
    axs[0].set_title("Original")
    axs[0].axis("off")

    axs[1].imshow(masked)
    axs[1].set_title("Masked (Noise)")
    axs[1].axis("off")

    axs[2].imshow(final)
    axs[2].set_title("Generated Center")
    axs[2].axis("off")

    plt.suptitle(f"Description: {caption}", fontsize=12)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# Main Process
image_paths = [os.path.join(IMAGE_FOLDER, f) for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(".jpg")]

for i, path in enumerate(image_paths[:10]):
    print(f"Processing image {i+1}: {os.path.basename(path)}")

    # Load and resize image
    original = Image.open(path).convert("RGB")
    original = resize(original)

    # Generate and print image description
    caption = generate_caption(original)
    print(f"Image {i+1} Description: {caption}")

    # Create mask and visual noise version
    mask = create_circular_mask_pil(original.size)
    np_img = np.array(original)
    np_mask = np.array(mask)
    masked_img_np = np_img.copy()
    noise = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    masked_img_np[np_mask == 255] = noise[np_mask == 255]
    masked_image_vis = Image.fromarray(masked_img_np)

    # Run inpainting
    result = pipe(prompt=prompt, image=original, mask_image=mask).images[0]

    # Save side-by-side comparison with caption
    save_side_by_side(original, masked_image_vis, result, caption, os.path.join(OUTPUT_FOLDER, f"result_{i}.png"))
