import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import torch
from torchvision.ops import nms
import yaml
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def load_class_names(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data.get('names', [])


def preprocess_image(input_path, output_path, size=(512, 512)):
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"[ERROR] Image not found: {input_path}")
    img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    img_resized = cv2.resize(img_norm, size, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output_path), img_resized)
    print(f"[INFO] Preprocessed image saved to: {output_path}")
    return str(output_path)


def apply_nms(boxes, scores, iou_threshold=0.5):
    keep = nms(boxes, scores, iou_threshold)
    return keep.cpu().numpy()


def get_confidentiality_label(score):
    if score >= 0.85:
        return "High Confidentiality"
    elif score >= 0.60:
        return "Medium Confidentiality"
    else:
        return "Low Confidentiality"


def detect_and_process(model_path, image_path, class_names, iou_threshold=0.5):
    model = YOLO(model_path)
    results = model(image_path)

    for r in results:
        boxes = r.boxes.xyxy.cpu()
        scores = r.boxes.conf.cpu()
        classes = r.boxes.cls.cpu()

        if boxes.shape[0] == 0:
            print("[INFO] No detection found.")
            return r.orig_img, "No detection found."

        keep_indices = apply_nms(boxes, scores, iou_threshold)
        if len(keep_indices) == 0:
            print("[INFO] All detections have been removed by the NMS.")
            return r.orig_img, "All detections have been removed by the NMS."

        img_filtered = r.orig_img.copy()
        plot_text_lines = []

        print("🧠 Detections after NMS:")
        for idx in keep_indices:
            box = boxes[idx].numpy().astype(int)
            cls = int(classes[idx].item())
            score = float(scores[idx].item())
            class_name = class_names[cls] if cls < len(class_names) else str(cls)
            confidence = get_confidentiality_label(score)

            label = f"{class_name}: {score:.2f} ({confidence})"
            print_line = f"→ BBox: {box.tolist()} | Class: {class_name} | Score: {score:.2f} | Confidentiality: {confidence}"
            print(print_line)
            plot_text_lines.append(print_line)

            cv2.rectangle(img_filtered, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(img_filtered, label, (box[0], box[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return img_filtered, "\n".join(plot_text_lines)


def process():
    if not img_var.get():
        messagebox.showerror("Error", "Select image first")
        return

    try:
        yaml_path = os.path.join(project_root, 'dataset/data.yaml')
        class_names = load_class_names(yaml_path)
        preprocessed_path = Path(os.path.join(project_root, "temp/preprocessed_input.jpg"))
        processed_image_path = preprocess_image(img_var.get(), preprocessed_path)

        result_img, info = detect_and_process(model_var.get(), processed_image_path, class_names)

        # Display in UI
        img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # Scale to fit better in UI (keep aspect ratio)
        max_size = 500
        if w > h:
            new_w = max_size
            new_h = int(h * max_size / w)
        else:
            new_h = max_size
            new_w = int(w * max_size / h)

        img_pil = Image.fromarray(img_rgb).resize((new_w, new_h), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_pil)

        img_label.config(image=img_tk)
        img_label.image = img_tk

        info_text.delete(1.0, tk.END)
        info_text.insert(1.0, info)

    except Exception as e:
        messagebox.showerror("Error", str(e))


# UI
root = tk.Tk()
root.title("Lung Cancer Detection")
root.geometry("800x700")

img_var = tk.StringVar()
model_var = tk.StringVar(value=os.path.join(project_root, 'runs/train_dataset_new_v2/weights/best.pt'))

# Controls
tk.Button(root, text="Select Image", command=lambda: img_var.set(filedialog.askopenfilename(
    filetypes=[("All Images", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"), ("JPEG", "*.jpg *.jpeg"), ("PNG", "*.png"),
               ("All Files", "*.*")]))).pack(pady=5)
tk.Entry(root, textvariable=img_var, width=80, state="readonly").pack(pady=5)

tk.Button(root, text="Select Model",
          command=lambda: model_var.set(filedialog.askopenfilename(filetypes=[("Models", "*.pt")]))).pack(pady=5)
tk.Entry(root, textvariable=model_var, width=80, state="readonly").pack(pady=5)

tk.Button(root, text="🔬 PROCESS", command=process, bg="lightgreen", font=("Arial", 12)).pack(pady=10)

# Results
img_label = tk.Label(root, text="Result will appear here", bg="lightgray")
img_label.pack(pady=10)

info_text = tk.Text(root, height=8, width=80)
info_text.pack(pady=5, fill="x", padx=10)

root.mainloop()