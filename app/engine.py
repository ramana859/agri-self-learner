import io
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

class AdvancedVectorEngine:
    def __init__(self):
        # Load a specialized ResNet architecture for deep texture extraction
        base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        # Strip the final 1000-class head, keeping the 2048-dimensional pooling layer
        self.features_extractor = nn.Sequential(*list(base_model.children())[:-1])
        self.features_extractor.eval()
        
        # Specialized image standardization pipeline
        self.transformer = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224, 224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_necessity_content(self, image_bytes: bytes) -> Image.Image:
        """Isolates the plant leaf and sharpens fine-grained textures."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
        orig_h, orig_w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Dynamic mask to capture both healthy greens and chlorotic yellows/browns
        lower_bound = np.array([10, 15, 15])
        upper_bound = np.array([100, 255, 255])
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            all_contours = np.vstack(contours)
            x, y, w, h = cv2.boundingRect(all_contours)
            
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(orig_w - x, w + (padding * 2))
            h = min(orig_h - y, h + (padding * 2))

            cropped_img = img[y:y+h, x:x+w]
            
            # CRITICAL: Enhance contrast so the model can distinguish blistered 
            # virus mosaic wrinkles from flat blight necrosis spots
            lab = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            enhanced_img = cv2.merge((cl,a,b))
            cropped_img = cv2.cvtColor(enhanced_img, cv2.COLOR_LAB2BGR)

            cropped_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
            return Image.fromarray(cropped_rgb)
        
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    def execute_vectorization(self, image_bytes: bytes) -> list[float]:
        """Generates a highly discriminative 2048-dimensional disease vector."""
        filtered_leaf_image = self.extract_necessity_content(image_bytes)
        tensor = self.transformer(filtered_leaf_image).unsqueeze(0)
        
        with torch.no_grad():
            pooled_output = self.features_extractor(tensor)
            
        return pooled_output.squeeze().tolist()

# Instantiate the advanced engine singleton instance
vector_engine = AdvancedVectorEngine()
