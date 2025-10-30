import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
import json
from typing import Dict, List, Tuple
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


class ImageClassifier:
    def __init__(self, checkpoint_path: str, class_names: List[str], device: str = None):
        """
        Initialize the image classifier with a trained model checkpoint.
        
        Args:
            checkpoint_path: Path to the saved model checkpoint (.pt file)
            class_names: List of class names in the order they were used during training
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = class_names
        
        # Load the model
        self.model = self._load_model(checkpoint_path)
        
        # Define image transforms (should match training transforms)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, checkpoint_path: str) -> nn.Module:
        """Load the trained model from checkpoint."""
        print(f"Loading model from {checkpoint_path}")

        # Load checkpoint first to inspect its structure
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Create EfficientNet model exactly as in training
        try:
            weights = models.EfficientNet_B0_Weights.DEFAULT
            model = models.efficientnet_b0(weights=weights)
        except AttributeError:
            model = models.efficientnet_b0(pretrained=True)

        num_classes = len(self.class_names)

        # Replace ONLY the last layer of classifier (same as training)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

        # Handle different checkpoint formats
        try:
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print("Loaded from 'model_state_dict' key")
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
                print("Loaded from 'state_dict' key")
            else:
                model.load_state_dict(checkpoint)
                print("Loaded directly from checkpoint")
        except RuntimeError as e:
            print(f"Error loading model: {e}")
            # If there's still an issue, let's inspect what we have
            print("Available keys in checkpoint:")
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint

            # Print first few keys to debug
            keys = list(state_dict.keys())
            print(f"First 5 keys: {keys[:5]}")
            print(f"Last 5 keys: {keys[-5:]}")
            raise e

        model.to(self.device)
        model.eval()
        print(f"Model loaded successfully on {self.device}")
        return model
    
    def _auto_detect_model_architecture(self, checkpoint, num_classes):
        """Try to automatically detect the model architecture from checkpoint keys."""
        # Get state dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # Check for EfficientNet variants
        efficientnet_variants = ['b0', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7']
        
        for variant in efficientnet_variants:
            try:
                model_fn = getattr(models, f'efficientnet_{variant}')
                model = model_fn(weights=None)
                
                # Replace classifier
                model.classifier = nn.Sequential(
                    nn.Dropout(p=0.2, inplace=True),
                    nn.Linear(model.classifier[1].in_features, num_classes)
                )
                
                # Try to load
                model.load_state_dict(state_dict)
                print(f"Successfully loaded with EfficientNet-{variant.upper()}")
                return model
            except:
                continue
        
        # If EfficientNet doesn't work, try ResNet variants
        resnet_variants = [18, 34, 50, 101, 152]
        for variant in resnet_variants:
            try:
                model_fn = getattr(models, f'resnet{variant}')
                model = model_fn(weights=None)
                model.fc = nn.Linear(model.fc.in_features, num_classes)
                model.load_state_dict(state_dict)
                print(f"Successfully loaded with ResNet-{variant}")
                return model
            except:
                continue
        
        raise RuntimeError("Could not determine model architecture from checkpoint")
    
    # ...existing code...
    def classify_image(self, image_path: Path) -> Tuple[str, float, List[float]]:
        """
        Classify a single image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (predicted_class, confidence, all_probabilities)
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, predicted_idx = torch.max(probabilities, 0)
                
                predicted_class = self.class_names[predicted_idx.item()]
                confidence_score = confidence.item()
                all_probs = probabilities.cpu().numpy().tolist()
                
                return predicted_class, confidence_score, all_probs
                
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return "error", 0.0, [0.0] * len(self.class_names)

    def classify_directory(self, directory_path: str, confidence_threshold: float = 0.5, diff_threshold: float = 0.1) -> Dict:
        """
        Classify all images in a directory and its subdirectories.
        
        Args:
            directory_path: Path to directory containing images
            confidence_threshold: Minimum confidence threshold for predictions
            diff_threshold: Minimum difference threshold for predictions

        Returns:
            Dictionary with classification results
        """
        directory = Path(directory_path)
        if not directory.exists():
            raise ValueError(f"Directory {directory_path} does not exist")
        
        # Find all image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(directory.rglob(ext))
            image_paths.extend(directory.rglob(ext.upper()))
        
        print(f"Found {len(image_paths)} images to classify")
        
        results = {
            'metadata': {
                'total_images': len(image_paths),
                'model_checkpoint': str(self.device),
                'class_names': self.class_names,
                'confidence_threshold': confidence_threshold
            },
            'classifications': {},
            'summary': {class_name: 0 for class_name in self.class_names},
            'low_confidence': []
        }
        
        # Classify each image
        for img_path in tqdm(image_paths, desc="Classifying images"):
            rel_path = str(img_path.relative_to(directory))
            predicted_class, confidence, all_probs = self.classify_image(img_path)
            
            # Store results
            results['classifications'][rel_path] = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': dict(zip(self.class_names, all_probs)),
                'full_path': str(img_path)
            }
            
            # Update summary
            if confidence >= confidence_threshold and predicted_class != "error":
                results['summary'][predicted_class] += 1
            else:
                results['low_confidence'].append({
                    'path': rel_path,
                    'predicted_class': predicted_class,
                    'confidence': confidence
                })
        
        return results

    def classify_pixmap(self, pixmap) -> Tuple[str, float, List[float]]:
        """
        Classify an image from a PyMuPDF pixmap object.
        
        Args:
            pixmap: PyMuPDF Pixmap object from read_picture_bbox_return_array
            
        Returns:
            Tuple of (predicted_class, confidence, all_probabilities)
        """
        try:
            # Convert pixmap to PIL Image
            img_data = pixmap.pil_tobytes(format="PNG")
            from io import BytesIO
            image = Image.open(BytesIO(img_data)).convert('RGB')
            
            # Preprocess image
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, predicted_idx = torch.max(probabilities, 0)
                
                predicted_class = self.class_names[predicted_idx.item()]
                confidence_score = confidence.item()
                all_probs = probabilities.cpu().numpy().tolist()
                
                return predicted_class, confidence_score, all_probs
                
        except Exception as e:
            print(f"Error processing pixmap: {e}")
            return "error", 0.0, [0.0] * len(self.class_names)

    def save_results(self, results: Dict, output_path: str):
        """Save classification results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {output_path}")
    
    def create_summary_report(self, results: Dict) -> pd.DataFrame:
        """Create a summary report as a pandas DataFrame."""
        summary_data = []
        
        for class_name, count in results['summary'].items():
            percentage = (count / results['metadata']['total_images']) * 100
            summary_data.append({
                'Class': class_name,
                'Count': count,
                'Percentage': f"{percentage:.2f}%"
            })
        
        summary_df = pd.DataFrame(summary_data)
        return summary_df


def main():
    """Example usage of the ImageClassifier."""
    
    # Configuration - UPDATE THESE PATHS AND CLASS NAMES
    checkpoint_path = "runs/geology_cls/best.pt"
    
    # Define your class names (update based on your training classes)
    class_names = [
        "boreholes",
        "geological_sections", 
        "maps",
        "other",
        "seismic_sections"
        # Add your actual class names here
    ]
    
    # Directory containing images to classify
    image_directory = "P:/11211476-ragss/image_database_2"

    # Output path for results
    output_file = "classifier_all/image_classification_results.json"

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Initialize classifier
    classifier = ImageClassifier(
        checkpoint_path=checkpoint_path,
        class_names=class_names,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Classify all images in directory
    print(f"Starting classification of images in: {image_directory}")
    results = classifier.classify_directory(
        directory_path=image_directory,
        confidence_threshold=0.7
    )
    
    # Save results
    classifier.save_results(results, output_file)
    
    # Create and display summary
    summary_df = classifier.create_summary_report(results)
    print("\nClassification Summary:")
    print(summary_df)
    
    # Display low confidence predictions
    if results['low_confidence']:
        print(f"\nFound {len(results['low_confidence'])} low confidence predictions")
        print("First 24 low confidence predictions:")
        for item in results['low_confidence'][:10]:
            print(f"  {item['path']}: {item['predicted_class']} ({item['confidence']:.3f})")
    
    # create figures 24 first
    first_24 = list(results['classifications'].items())[:24]
    for name, metadata in first_24:
        try:
            fig, axs = plt.subplots(1, 2, figsize=(10, 5))
            # open figure from full path
            image = Image.open(metadata['full_path'])
            axs[0].imshow(image)
            axs[0].set_title(f"Input Image: {name}")
            axs[0].axis('off')

            axs[1].barh(list(metadata['probabilities'].keys()), list(metadata['probabilities'].values()))
            axs[1].set_title(f"Class Probabilities: {name}")
            axs[1].set_xlabel("Probability")
            axs[1].set_ylabel("Class")

            plt.tight_layout()
            plt.savefig(f"classifier_all/{name.replace('/', '_')}.png")
            plt.close(fig)
        except Exception as e:
            print(f"Error processing image {name}: {e}")
            plt.close(fig)
            continue

    print(f"\nClassification complete! Results saved to: {output_file}")


if __name__ == "__main__":
    main()