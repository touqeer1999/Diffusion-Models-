# Diffusion-Based Image Inpainting with Automated Descriptions

## Project Overview
This project leverages Diffusion Models to regenerate missing central regions of classical paintings using AI. Additionally, it integrates an image captioning model to automatically generate descriptive text for each painting before inpainting. The project combines image restoration and automated documentation into a single pipeline.

---

## Features
- **Image Inpainting:** Automatically restores missing parts of paintings using Stable Diffusion.
- **Automated Captions:** Generates a description of each painting using the BLIP model.
- **Visualization:** Saves side-by-side comparisons of original, masked (noise-filled), and inpainted images.
- **Simple Configuration:** Easily adjustable image folders and prompts.

---

## Folder Structure
```
/Project_Root
    /Paintings/testing          # Input painting images
    /output_inpaint             # Outputs (side-by-side images)
    dep.py                      # Main code file
    README.md                   # This file
    Deeplearning report.pdf            # Full project report
```

---

## Installation
1. Create a Python virtual environment:
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # For Mac/Linux
    .venv\Scripts\activate     # For Windows
    ```

2. Install required libraries:
    ```bash
    pip install torch diffusers transformers matplotlib pillow
    ```

---

## Usage
1. Place your input images (paintings) inside `/Paintings/testing/`.
2. Run the main script:
    ```bash
    python dep.py
    ```
3. Outputs will be saved inside `/output_inpaint/`, showing:
    - Original Image
    - Masked Image (with random noise)
    - AI-Generated Center
    - Image Description (as a title)

---

## Models Used
- **Stable Diffusion Inpainting:** `stable-diffusion-v1-5/stable-diffusion-inpainting` from Hugging Face.
- **BLIP Image Captioning:** `Salesforce/blip-image-captioning-base` from Hugging Face.

Both models are loaded automatically through the Hugging Face `from_pretrained` API.

---

## Example Output
Each generated result includes:
- Left: Original painting
- Middle: Masked image (with noise)
- Right: AI-generated center based on prompt
- Caption at the top describing the painting

---

## Challenges Faced
- Handling large model downloads.
- Managing GPU memory during processing.
- Disabling NSFW filters for artistic images.

---

## Future Improvements
- Fine-tune models specifically for painting datasets.
- Try dynamic prompts based on auto-generated captions.
- Expand to other types of artistic restorations (e.g., sculptures, murals).

---


