# 🎭 Emotion Detection CNN with AI Integration

Advanced emotion detection system using Convolutional Neural Networks with explainable AI (Grad-CAM) visualization and modern web interface.

## ✨ Features

### 🤖 **AI Models**
- **Custom CNN**: Deep 4-block architecture with BatchNormalization
- **Transfer Learning**: MobileNetV2-based model for better performance
- **Smart Model Detection**: Automatic model type identification

### 🧠 **AI Explainability**
- **Grad-CAM Visualization**: Understand what the AI focuses on
- **Attention Heatmaps**: Visual explanations for predictions
- **Feature Importance**: See which facial features matter most

### 🌐 **Modern Web Interface**
- **Streamlit App**: Beautiful, responsive web interface
- **Real-time Analysis**: Upload and analyze images instantly
- **Interactive Charts**: Emotion probability distributions
- **Professional UI**: Modern design with gradients and animations

### 📊 **Advanced Analytics**
- **Comprehensive Metrics**: Confusion matrix, classification reports
- **Training Visualization**: Loss/accuracy curves with learning rate schedules
- **Performance Comparison**: Compare different models
- **Batch Processing**: Analyze multiple images at once

### 📹 **Real-time Detection**
- **Webcam Integration**: Live emotion detection from camera
- **Face Tracking**: Multiple face support
- **Smoothing Buffer**: Stable predictions over time
- **Performance Monitoring**: FPS counter and optimization

## 🚀 Quick Start

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd emotion-cnn
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare dataset**
```
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

### Training Models

#### Train Custom CNN
```bash
cd src
python train.py
```

#### Train Transfer Learning Model
```bash
cd src
python train_transfer.py
```

### Running the Application

#### Web Interface (Recommended)
```bash
streamlit run app.py
```

#### Command Line Prediction
```bash
# Single image with Grad-CAM
python src/predict_improved.py --image path/to/image.jpg --model model/model_transfer_final.h5 --gradcam

# Batch processing
python src/predict_improved.py --batch dataset/test/ --output results.csv

# List available models
python src/predict_improved.py --list-models
```

#### Real-time Webcam
```bash
python src/webcam.py
```

## 📁 Project Structure

```
emotion-cnn/
├── 📁 src/                          # Source code
│   ├── 🐍 train.py                  # Custom CNN training
│   ├── 🐍 train_transfer.py         # Transfer learning training
│   ├── 🐍 predict_improved.py       # Enhanced prediction with AI
│   ├── 🐍 webcam.py                 # Real-time webcam detection
│   ├── 🐍 utils.py                  # Utility functions
│   └── 🐍 gradcam.py                # Grad-CAM implementation
├── 📁 model/                        # Trained models
├── 📁 results/                      # Training results and visualizations
├── 📁 dataset/                      # Training/test data
├── 🐍 config.py                     # Configuration management
├── 🐍 app.py                        # Streamlit web application
├── 📄 requirements.txt              # Python dependencies
└── 📄 README.md                     # This file
```

## 🎯 Model Performance

### CNN Custom Model
- **Architecture**: 4 convolutional blocks + 2 dense layers
- **Input**: 48x48 grayscale images
- **Parameters**: ~4.3M
- **Accuracy**: ~65-70% on FER2013

### Transfer Learning Model
- **Base**: MobileNetV2 (ImageNet pretrained)
- **Input**: 96x96 RGB images
- **Parameters**: ~13.8M
- **Accuracy**: ~75-80% on FER2013

## 🧠 AI Explainability (Grad-CAM)

Grad-CAM (Gradient-weighted Class Activation Mapping) helps visualize what parts of the image the model focuses on:

```python
# Generate Grad-CAM visualization
from src.gradcam import create_gradcam_visualization

create_gradcam_visualization(
    model_path="model/model_transfer_final.h5",
    image_path="test_image.jpg",
    config=config,
    save_path="gradcam_result.png"
)
```

**Interpretation:**
- 🔴 **Red/Yellow**: High attention areas
- 🔵 **Blue**: Low attention areas
- 👀 **Focus**: Eyes, mouth, eyebrows

## 🌐 Web Interface Features

### 📸 Image Upload Tab
- Drag-and-drop image upload
- Real-time emotion prediction
- Interactive probability charts
- Detailed results table

### 🧠 AI Explainability Tab
- Grad-CAM visualization generation
- Interactive attention maps
- Model interpretation guide

### 📊 Model Analysis Tab
- Performance metrics
- Model comparison
- Training history visualization

## ⚙️ Configuration

The project uses a centralized configuration system:

```python
from config import model_config, webcam_config

# Access configuration
print(model_config.emotion_labels)  # ['angry', 'disgust', ...]
print(model_config.img_size_transfer)  # (96, 96)
```

## 🔧 Advanced Usage

### Custom Model Training

```python
# Modify training parameters in config.py
model_config.epochs_cnn = 100
model_config.learning_rate_cnn = 0.0005
model_config.batch_size_cnn = 128
```

### Batch Processing

```python
# Process entire directory
python src/predict_improved.py \
    --batch dataset/test/ \
    --model model/model_transfer_final.h5 \
    --output batch_results.csv
```

### Model Evaluation

```python
from src.utils import plot_confusion_matrix, print_classification_report

# Generate confusion matrix
plot_confusion_matrix(y_true, y_pred, labels=emotion_labels)

# Print detailed report
print_classification_report(y_true, y_pred, emotion_labels)
```

## 🐛 Troubleshooting

### Common Issues

1. **Model Loading Error**
   ```bash
   # Check model file exists
   python src/predict_improved.py --list-models
   ```

2. **Memory Issues**
   ```python
   # Reduce batch size in config.py
   model_config.batch_size_cnn = 32
   ```

3. **Grad-CAM Errors**
   ```bash
   # Ensure model has convolutional layers
   # Transfer learning models work best
   ```

### Performance Optimization

- **GPU**: Enable CUDA for TensorFlow
- **Batch Size**: Adjust based on available memory
- **Image Size**: Smaller images = faster inference
- **Model Selection**: Transfer learning usually performs better

## 📈 Future Enhancements

- [ ] **Real-time API**: FastAPI endpoint for integration
- [ ] **Mobile App**: React Native/Flutter application
- [ ] **Video Analysis**: Emotion detection in videos
- [ ] **Multi-face Support**: Detect multiple emotions simultaneously
- [ ] **Model Optimization**: Quantization for edge devices
- [ ] **Advanced AI**: Transformer-based models

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [FER2013 Dataset](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge)
- [TensorFlow](https://tensorflow.org/) for deep learning framework
- [Streamlit](https://streamlit.io/) for web interface
- [Grad-CAM](https://arxiv.org/abs/1610.02391) for explainable AI

## 📞 Contact

[Your Name] - [Your Email] - [Your GitHub]

---

⭐ **Star this repository if it helped you!**