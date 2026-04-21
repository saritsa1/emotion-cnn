"""
AI explainability utilities for emotion detection
"""
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Dict, Any
import os

class GradCAM:
    """Grad-CAM implementation for CNN model explainability"""
    
    def __init__(self, model: Model, layer_name: Optional[str] = None):
        """
        Initialize Grad-CAM
        
        Args:
            model: Keras model
            layer_name: Target layer name (if None, will find last conv layer)
        """
        self.model = model
        self.layer_name = layer_name or self._find_last_conv_layer()
        
        # Build Grad-CAM model
        self.grad_model = self._build_grad_model()
    
    def _find_last_conv_layer(self) -> str:
        """Find the last convolutional layer"""
        for layer in reversed(self.model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer.name
        raise ValueError("No convolutional layer found in the model")
    
    def _build_grad_model(self) -> Model:
        """Build model that returns both activations and gradients"""
        grad_model = Model(
            inputs=[self.model.inputs],
            outputs=[self.model.get_layer(self.layer_name).output, self.model.output]
        )
        return grad_model
    
    def compute_heatmap(self, image_array: np.ndarray, 
                       class_idx: int,
                       eps: float = 1e-8) -> np.ndarray:
        """
        Compute Grad-CAM heatmap
        
        Args:
            image_array: Preprocessed image array (1, H, W, C)
            class_idx: Target class index
            eps: Small value to avoid division by zero
            
        Returns:
            Heatmap as numpy array
        """
        with tf.GradientTape() as tape:
            # Forward pass
            conv_outputs, predictions = self.grad_model(image_array)
            
            # Get the score for target class
            loss = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the convolutional layer outputs
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU and normalize
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + eps)
        heatmap = heatmap.numpy()
        
        return heatmap
    
    def overlay_heatmap(self, image_path: str, 
                       heatmap: np.ndarray,
                       alpha: float = 0.4,
                       colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """
        Overlay heatmap on original image
        
        Args:
            image_path: Path to original image
            heatmap: Grad-CAM heatmap
            alpha: Transparency factor
            colormap: OpenCV colormap
            
        Returns:
            Overlayed image
        """
        # Load original image
        original_img = cv2.imread(image_path)
        if original_img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Resize heatmap to match original image
        heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
        
        # Apply colormap
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        
        # Overlay
        overlayed = cv2.addWeighted(original_img, 1 - alpha, heatmap, alpha)
        
        return overlayed
    
    def visualize_gradcam(self, image_path: str,
                         image_array: np.ndarray,
                         predicted_class: int,
                         class_names: List[str],
                         confidence: float,
                         save_path: Optional[str] = None) -> None:
        """
        Visualize Grad-CAM results
        
        Args:
            image_path: Path to original image
            image_array: Preprocessed image array
            predicted_class: Predicted class index
            class_names: List of class names
            confidence: Prediction confidence
            save_path: Path to save visualization
        """
        # Compute heatmap
        heatmap = self.compute_heatmap(image_array, predicted_class)
        
        # Get overlay
        overlayed = self.overlay_heatmap(image_path, heatmap)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        original_img = plt.imread(image_path)
        axes[0].imshow(original_img)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        overlayed_rgb = cv2.cvtColor(overlayed, cv2.COLOR_BGR2RGB)
        axes[2].imshow(overlayed_rgb)
        emotion_name = class_names[predicted_class]
        axes[2].set_title(f'Overlay\n{emotion_name} ({confidence:.1f}%)', 
                         fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()

class IntegratedGradients:
    """Integrated Gradients implementation for model explainability"""
    
    def __init__(self, model: Model):
        """
        Initialize Integrated Gradients
        
        Args:
            model: Keras model
        """
        self.model = model
    
    def interpolate_images(self, baseline: np.ndarray, 
                          image: np.ndarray, 
                          alphas: np.ndarray) -> np.ndarray:
        """
        Interpolate between baseline and image
        
        Args:
            baseline: Baseline image (usually zeros)
            image: Target image
            alphas: Interpolation coefficients
            
        Returns:
            Interpolated images
        """
        alphas_x = alphas.reshape(-1, 1, 1, 1)
        baseline_x = baseline.reshape(1, -1)
        input_x = image.reshape(1, -1)
        delta = input_x - baseline_x
        
        interpolated = baseline_x + alphas_x * delta
        return interpolated.reshape(-1, *image.shape)
    
    def compute_gradients(self, interpolated: np.ndarray, 
                       target_class_idx: int) -> np.ndarray:
        """
        Compute gradients for interpolated images
        
        Args:
            interpolated: Interpolated images
            target_class_idx: Target class index
            
        Returns:
            Gradients
        """
        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            predictions = self.model(interpolated)
            target_output = predictions[:, target_class_idx]
        
        gradients = tape.gradient(target_output, interpolated)
        return gradients
    
    def integrated_gradients(self, image: np.ndarray, 
                           target_class_idx: int,
                           baseline: Optional[np.ndarray] = None,
                           m_steps: int = 50) -> np.ndarray:
        """
        Compute integrated gradients
        
        Args:
            image: Input image
            target_class_idx: Target class index
            baseline: Baseline image (default: zeros)
            m_steps: Number of interpolation steps
            
        Returns:
            Integrated gradients
        """
        if baseline is None:
            baseline = np.zeros_like(image)
        
        # Generate alphas
        alphas = np.linspace(0, 1, m_steps)
        
        # Interpolate images
        interpolated = self.interpolate_images(baseline, image, alphas)
        
        # Compute gradients
        gradients = self.compute_gradients(interpolated, target_class_idx)
        
        # Average gradients and multiply by (image - baseline)
        avg_gradients = np.mean(gradients, axis=0)
        integrated_grad = (image - baseline) * avg_gradients
        
        return integrated_grad

def create_gradcam_visualization(model_path: str, 
                                image_path: str,
                                config: Dict[str, Any],
                                save_path: Optional[str] = None) -> None:
    """
    Create Grad-CAM visualization for emotion detection
    
    Args:
        model_path: Path to trained model
        image_path: Path to test image
        config: Configuration object
        save_path: Path to save visualization
    """
    from tensorflow.keras.models import load_model
    
    # Load model
    model = load_model(model_path)
    
    # Create Grad-CAM
    gradcam = GradCAM(model)
    
    # Preprocess image
    target_size = config.get('img_size_transfer', (96, 96))
    color_mode = 'rgb'
    
    img = load_img(image_path, target_size=target_size, color_mode=color_mode)
    img_array = img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Make prediction to get class
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_class = np.argmax(predictions)
    confidence = predictions[predicted_class] * 100
    
    # Get emotion labels
    emotion_labels = config.get('emotion_labels', 
                             ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'])
    
    # Visualize
    gradcam.visualize_gradcam(
        image_path=image_path,
        image_array=img_array,
        predicted_class=predicted_class,
        class_names=emotion_labels,
        confidence=confidence,
        save_path=save_path
    )
    
    print(f"✅ Grad-CAM visualization created")
    print(f"🎯 Predicted emotion: {emotion_labels[predicted_class]}")
    print(f"🎯 Confidence: {confidence:.2f}%")
