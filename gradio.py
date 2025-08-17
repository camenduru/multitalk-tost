import gradio as gr
import json
import tempfile
import os
import subprocess
import shutil

def generate_video(prompt, image, audio1, audio2):
    # Change to the working directory (redundant if %cd is used, but safe)
    os.chdir("/content/MultiTalk")
    
    with tempfile.TemporaryDirectory() as tempdir:
        # Save image to temporary file
        image_path = os.path.join(tempdir, "input_image.png")
        image.save(image_path)
        
        if audio1 is None:
            return "Audio file for person 1 is required."
        
        # Handle audio1: copy to tempdir (preserve original extension)
        audio1_ext = os.path.splitext(audio1)[1]  # e.g., .mp3, .wav
        audio1_path = os.path.join(tempdir, f"input_audio1{audio1_ext}")
        shutil.copy(audio1, audio1_path)
        
        # Initialize cond_audio
        cond_audio = {
            "person1": audio1_path
        }
        
        # Handle audio2 if provided
        audio_type = None
        if audio2 is not None:
            audio2_ext = os.path.splitext(audio2)[1]
            audio2_path = os.path.join(tempdir, f"input_audio2{audio2_ext}")
            shutil.copy(audio2, audio2_path)
            cond_audio["person2"] = audio2_path
            audio_type = "para"
        
        # Create JSON data
        json_data = {
            "prompt": prompt,
            "cond_image": image_path,
            "cond_audio": cond_audio
        }
        if audio_type:
            json_data["audio_type"] = audio_type
        
        # Save JSON to temporary file
        json_path = os.path.join(tempdir, "input.json")
        with open(json_path, "w") as f:
            json.dump(json_data, f)
        
        # Define the output file name
        output_file_name = "output_video"
        output_path = f"{output_file_name}.mp4"  # Assuming MP4 output
        
        # Build the command
        cmd = [
            "python", "generate_multitalk.py",
            "--ckpt_dir", "/content/MultiTalk/weights/Wan2.1-I2V-14B-480P",
            "--wav2vec_dir", "/content/MultiTalk/weights/chinese-wav2vec2-base",
            "--input_json", json_path,
            "--quant", "int8",
            "--quant_dir", "/content/MultiTalk/weights/MeiGen-MultiTalk",
            "--lora_dir", "/content/MultiTalk/weights/MeiGen-MultiTalk/quant_models/quant_model_int8_FusionX.safetensors",
            "--lora_scale", "1.0",
            "--sample_text_guide_scale", "1.0",
            "--sample_audio_guide_scale", "2.0",
            "--sample_steps", "8",
            "--mode", "streaming",
            "--num_persistent_param_in_dit", "0",
            "--save_file", output_file_name,
            "--sample_shift", "2"
        ]
        
        # Run the command with better logging
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            if result.stdout:
                print("Command output:", result.stdout)  # For debug
        except subprocess.CalledProcessError as e:
            return f"Error running command: {e.stderr}\nStdout: {e.stdout}"
        
        # Return the generated video file
        if os.path.exists(output_path):
            return output_path
        else:
            return "Video generation failed; output file not found."

# Create Gradio interface
demo = gr.Interface(
    fn=generate_video,
    inputs=[
        gr.Textbox(label="Prompt"),
        gr.Image(label="Condition Image", type="pil"),
        gr.Audio(label="Condition Audio Person 1", type="filepath"),
        gr.Audio(label="Condition Audio Person 2 (Optional)", type="filepath")
    ],
    outputs=gr.Video(label="Generated Video"),
    title="MultiTalk Video Generator",
    description="Enter a prompt, upload an image, audio for person 1, and optionally audio for person 2 to generate a video."
)

demo.queue().launch(inline=False, share=False, debug=True, server_name='0.0.0.0', server_port=7860, allowed_paths=["/content"])