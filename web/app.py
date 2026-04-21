"""
Professional Streamlit web application for emotion detection
"""
import streamlit as st
import sys
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
import io
import base64

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils import EmotionPredictor, VisualizationUtils, ModelUtils
from core.explainability import create_gradcam_visualization
from configs.settings import get_model_config, get_web_config

# Page configuration
def configure_page():
    """Configure Streamlit page settings"""
    config = get_web_config()
    
    st.set_page_config(
        page_title=config.title,
        page_icon="🎭",
        layout=config.layout,
        initial_sidebar_state=config.sidebar_state
    )
    
    # Custom CSS
    st.markdown("""
    <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 2rem;
        }
        .emotion-card {
            padding: 1.5rem;
            border-radius: 15px;
            margin: 1rem 0;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        .metric-card {
            background: white;
            padding: 1rem;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            text-align: center;
            border-left: 4px solid #667eea;
        }
        .stButton > button {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 8px;
            font-weight: bold;
        }
        .stButton > button:hover {
            background: linear-gradient(90deg, #5a67d8 0%, #6b46c1 100%);
        }
    </style>
    """, unsafe_allow_html=True)

def load_models():
    """Load available models with caching"""
    @st.cache_resource
    def _load_models():
        models = {}
        config = get_model_config()
        
        model_files = [
            ("CNN Custom", os.path.join(config.model_dir, "model.h5")),
            ("CNN Final", os.path.join(config.model_dir, "cnn_final.h5")),
            ("Transfer Learning", os.path.join(config.model_dir, "model_transfer.h5")),
            ("Transfer Learning Final", os.path.join(config.model_dir, "model_transfer_final.h5")),
            ("Transfer Learning Best", os.path.join(config.model_dir, "best_model_transfer.h5"))
        ]
        
        for model_name, model_path in model_files:
            if os.path.exists(model_path):
                try:
                    info = ModelUtils.get_model_info(model_path)
                    if 'error' not in info:
                        models[model_name] = {
                            'path': model_path,
                            'type': info['model_type'],
                            'info': info
                        }
                        st.success(f"✅ Loaded {model_name}")
                    else:
                        st.error(f"❌ {model_name}: {info['error']}")
                except Exception as e:
                    st.error(f"❌ Failed to load {model_name}: {str(e)}")
            else:
                st.warning(f"⚠️ {model_name} not found")
        
        return models
    
    return _load_models()

def predict_emotion(image, model_info):
    """Predict emotion from image"""
    config = get_model_config()
    
    # Create predictor
    predictor = EmotionPredictor(model_info['path'], config.__dict__)
    
    # Make prediction
    result = predictor.predict_from_pil_image(image)
    
    return result

def create_emotion_chart(emotions_dict):
    """Create emotion probability chart"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    emotions = list(emotions_dict.keys())
    probabilities = list(emotions_dict.values())
    
    # Color mapping
    color_map = {
        'angry': '#FF0000',
        'disgust': '#FFFF00',
        'fear': '#FF00FF',
        'happy': '#00FF00',
        'neutral': '#00FFFF',
        'sad': '#0000FF',
        'surprise': '#FFA500'
    }
    colors = [color_map.get(emotion, '#808080') for emotion in emotions]
    
    bars = ax.barh(emotions, probabilities, color=colors)
    ax.set_xlabel('Probability (%)', fontsize=12)
    ax.set_title('Emotion Probability Distribution', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    
    # Add value labels
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        ax.text(prob + 1, bar.get_y() + bar.get_height()/2, 
                f'{prob:.1f}%', va='center', fontsize=10)
    
    plt.tight_layout()
    return fig

def render_sidebar():
    """Render sidebar with model selection and settings"""
    config = get_web_config()
    
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        # Model selection
        st.subheader("🤖 Model Selection")
        models = load_models()
        
        if not models:
            st.error("❌ No models found!")
            st.info("Please train a model first using CLI:")
            st.code("python cli/train.py --model-type cnn")
            return None, None
        
        model_names = list(models.keys())
        selected_model_name = st.selectbox(
            "Choose Model:",
            model_names,
            help="Select a trained model for emotion detection"
        )
        
        selected_model = models[selected_model_name]
        
        # Display model info
        st.info(f"""
        **Model Type:** {selected_model['type'].title()}  
        **File:** `{os.path.basename(selected_model['path'])}`  
        **Parameters:** {selected_model['info']['total_parameters']:,}  
        **File Size:** {selected_model['info']['file_size_mb']} MB
        """)
        
        # Advanced settings
        with st.expander("🔧 Advanced Settings"):
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="Minimum confidence for displaying results"
            )
            
            show_gradcam = st.checkbox(
                "Generate Grad-CAM",
                value=config.show_gradcam,
                help="Show AI explainability visualization"
            )
            
            show_probabilities = st.checkbox(
                "Show All Probabilities",
                value=True,
                help="Display probability for all emotions"
            )
        
        return selected_model, {
            'confidence_threshold': confidence_threshold,
            'show_gradcam': show_gradcam,
            'show_probabilities': show_probabilities
        }

def render_image_upload(selected_model, settings):
    """Render image upload tab"""
    st.header("📸 Upload Image for Emotion Detection")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png', 'webp'],
            help="Upload a clear face image for best results"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            if st.button("🔍 Analyze Emotion", type="primary"):
                with st.spinner("🤖 AI is analyzing emotions..."):
                    try:
                        result = predict_emotion(image, selected_model)
                        
                        # Check confidence threshold
                        if result['confidence'] < settings['confidence_threshold'] * 100:
                            st.warning(f"⚠️ Low confidence prediction: {result['confidence']:.1f}%")
                        
                        # Store results in session state
                        st.session_state.prediction_result = result
                        st.session_state.uploaded_image = image
                        
                        st.success("✅ Analysis completed!")
                        
                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")
    
    with col2:
        if 'prediction_result' in st.session_state:
            result = st.session_state.prediction_result
            
            # Main prediction card
            st.markdown(f"""
            <div class='emotion-card'>
                <h2>{result['predicted_emotion'].upper()}</h2>
                <h3>{result['confidence']:.1f}%</h3>
                <p>Model: {selected_model['type'].title()}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Probability chart
            if settings['show_probabilities']:
                fig = create_emotion_chart(result['all_emotions'])
                st.pyplot(fig, use_container_width=True)
            
            # Detailed results
            with st.expander("📋 Detailed Results"):
                df = pd.DataFrame(
                    list(result['all_emotions'].items()),
                    columns=['Emotion', 'Probability (%)']
                ).sort_values('Probability (%)', ascending=False)
                st.dataframe(df, use_container_width=True)

def render_model_analysis():
    """Render model analysis tab"""
    st.header("📊 Model Analysis")
    
    models = load_models()
    
    if not models:
        st.warning("⚠️ No models available for analysis")
        return
    
    # Model comparison
    st.subheader("🏆 Model Comparison")
    
    comparison_data = []
    for name, info in models.items():
        comparison_data.append({
            'Model': name,
            'Type': info['type'],
            'Parameters': info['info']['total_parameters'],
            'File Size (MB)': info['info']['file_size_mb'],
            'Layers': info['info']['num_layers']
        })
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True)
    
    # Model details
    st.subheader("🔍 Model Details")
    
    selected_model_for_details = st.selectbox(
        "Select model for details:",
        list(models.keys())
    )
    
    if selected_model_for_details:
        model_info = models[selected_model_for_details]['info']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Parameters", f"{model_info['total_parameters']:,}")
            st.metric("Trainable Parameters", f"{model_info['trainable_parameters']:,}")
            st.metric("File Size", f"{model_info['file_size_mb']} MB")
        
        with col2:
            st.metric("Input Shape", str(model_info['input_shape']))
            st.metric("Model Type", model_info['model_type'])
            st.metric("Layers", model_info['num_layers'])

def render_ai_explainability():
    """Render AI explainability tab"""
    st.header("🧠 AI Explainability")
    
    st.markdown("""
    **Grad-CAM (Gradient-weighted Class Activation Mapping)** helps us understand 
    what parts of image the AI model focuses on when making predictions.
    
    **How to interpret Grad-CAM:**
    - 🔴 **Red/Yellow areas**: High attention (important for prediction)
    - 🔵 **Blue areas**: Low attention
    - 👀 **Focus**: Eyes, mouth, eyebrows
    """)
    
    if 'prediction_result' in st.session_state and 'uploaded_image' in st.session_state:
        if st.button("🔬 Generate Grad-CAM Visualization"):
            with st.spinner("🧠 Generating AI explanation..."):
                try:
                    # Save uploaded image temporarily
                    temp_path = f"temp_{int(time.time())}.jpg"
                    st.session_state.uploaded_image.save(temp_path)
                    
                    # Generate Grad-CAM
                    config = get_model_config()
                    selected_model = st.session_state.get('selected_model')
                    
                    if selected_model:
                        gradcam_path = os.path.join(
                            config.results_dir,
                            f"gradcam_{int(time.time())}.png"
                        )
                        
                        create_gradcam_visualization(
                            selected_model['path'],
                            temp_path,
                            config.__dict__,
                            gradcam_path
                        )
                        
                        # Display result
                        if os.path.exists(gradcam_path):
                            result_image = Image.open(gradcam_path)
                            st.image(result_image, caption="Grad-CAM Visualization", use_column_width=True)
                            
                            st.success("✅ Grad-CAM visualization generated!")
                        else:
                            st.error("❌ Failed to generate Grad-CAM")
                        
                        # Clean up
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                    
                except Exception as e:
                    st.error(f"❌ Error generating Grad-CAM: {str(e)}")
    else:
        st.info("👆 Upload and analyze an image first to generate Grad-CAM visualization")

def main():
    """Main application"""
    # Configure page
    configure_page()
    
    # Header
    st.markdown('<h1 class="main-header">🎭 Emotion Detection AI</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
        <p style='font-size: 1.1rem; color: #666;'>
        Advanced AI-powered emotion detection with explainable AI (Grad-CAM) visualization
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Render sidebar
    selected_model, settings = render_sidebar()
    
    if selected_model:
        # Store selected model in session state
        st.session_state.selected_model = selected_model
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs([
        "📸 Image Upload", 
        "📊 Model Analysis", 
        "🧠 AI Explainability"
    ])
    
    with tab1:
        render_image_upload(selected_model, settings)
    
    with tab2:
        render_model_analysis()
    
    with tab3:
        render_ai_explainability()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>🤖 Built with TensorFlow, Streamlit, and Grad-CAM | 
        <a href='https://github.com' target='_blank'>GitHub</a></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
