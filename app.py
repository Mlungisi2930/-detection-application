"""
Emotion Detection Application using Watson NLP
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_watson.natural_language_understanding_v1 import Features, EmotionOptions
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
import os
from datetime import datetime

class EmotionDetector:
    def __init__(self, api_key, service_url):
        """
        Initialize Watson NLP client
        """
        authenticator = IAMAuthenticator(api_key)
        self.natural_language_understanding = NaturalLanguageUnderstandingV1(
            version='2022-04-07',
            authenticator=authenticator
        )
        self.natural_language_understanding.set_service_url(service_url)
    
    def analyze_emotion(self, text):
        """
        Analyze emotion from input text
        """
        try:
            response = self.natural_language_understanding.analyze(
                text=text,
                features=Features(emotion=EmotionOptions())
            ).get_result()
            
            return response['emotion']['document']['emotion']
        except Exception as e:
            st.error(f"Error analyzing emotion: {str(e)}")
            return None
    
    def get_dominant_emotion(self, emotions):
        """
        Get the dominant emotion from emotion scores
        """
        if emotions:
            return max(emotions.items(), key=lambda x: x[1])
        return None

def main():
    """
    Main Streamlit application
    """
    st.set_page_config(
        page_title="Emotion Detection App",
        page_icon="😊",
        layout="wide"
    )
    
    # App header
    st.title("🎭 Emotion Detection Application")
    st.markdown("---")
    
    # Sidebar for configuration
    st.sidebar.header("Configuration")
    
    # API credentials input
    api_key = st.sidebar.text_input("IBM Watson API Key", type="password")
    service_url = st.sidebar.text_input("Service URL", "https://api.us-south.natural-language-understanding.watson.cloud.ibm.com")
    
    # Initialize emotion detector
    if api_key and service_url:
        detector = EmotionDetector(api_key, service_url)
        
        # Main content area
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📝 Enter Text for Emotion Analysis")
            
            # Text input options
            input_method = st.radio(
                "Choose input method:",
                ["Type Text", "Sample Texts"]
            )
            
            text_to_analyze = ""
            
            if input_method == "Type Text":
                text_to_analyze = st.text_area(
                    "Enter your text here:",
                    height=150,
                    placeholder="Type your text here to analyze its emotional content..."
                )
            else:
                sample_texts = {
                    "Happy Example": "I'm absolutely thrilled! Today was the best day ever! I got promoted and my team celebrated with me. Everything is going perfectly!",
                    "Sad Example": "I feel so lonely and disappointed. Nothing seems to be working out for me lately. I just want to be alone.",
                    "Angry Example": "This is completely unacceptable! I'm furious about how I've been treated. This situation makes me so angry!",
                    "Fearful Example": "I'm really worried about what might happen tomorrow. The uncertainty is terrifying me. I don't know how to prepare.",
                    "Disgust Example": "That was absolutely revolting! I can't believe people would do something so disgusting and unethical."
                }
                
                selected_sample = st.selectbox(
                    "Choose a sample text:",
                    list(sample_texts.keys())
                )
                text_to_analyze = sample_texts[selected_sample]
                st.text_area("Sample Text:", text_to_analyze, height=150)
            
            # Analyze button
            if st.button("🔍 Analyze Emotion", type="primary") and text_to_analyze.strip():
                with st.spinner("Analyzing emotions..."):
                    emotions = detector.analyze_emotion(text_to_analyze)
                    
                    if emotions:
                        # Display results
                        st.subheader("📊 Emotion Analysis Results")
                        
                        # Dominant emotion
                        dominant_emotion, dominant_score = detector.get_dominant_emotion(emotions)
                        
                        # Emotion metrics
                        metrics_cols = st.columns(5)
                        emotion_icons = {
                            'joy': '😊',
                            'sadness': '😢',
                            'anger': '😠',
                            'fear': '😨',
                            'disgust': '🤢'
                        }
                        
                        for i, (emotion, score) in enumerate(emotions.items()):
                            with metrics_cols[i]:
                                st.metric(
                                    label=f"{emotion_icons.get(emotion, '❓')} {emotion.title()}",
                                    value=f"{score:.3f}",
                                    delta=f"{(score - 0.2):.3f}" if score > 0.2 else None
                                )
                        
                        # Visualizations
                        col_viz1, col_viz2 = st.columns(2)
                        
                        with col_viz1:
                            # Bar chart
                            fig, ax = plt.subplots(figsize=(10, 6))
                            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
                            bars = ax.bar(emotions.keys(), emotions.values(), color=colors)
                            ax.set_ylabel('Emotion Score')
                            ax.set_title('Emotion Distribution')
                            ax.set_ylim(0, 1)
                            
                            # Add value labels on bars
                            for bar in bars:
                                height = bar.get_height()
                                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                       f'{height:.3f}', ha='center', va='bottom')
                            
                            plt.xticks(rotation=45)
                            st.pyplot(fig)
                        
                        with col_viz2:
                            # Dominant emotion highlight
                            st.subheader("🎯 Dominant Emotion")
                            dominant_icon = emotion_icons.get(dominant_emotion, '❓')
                            st.markdown(f"""
                            <div style='text-align: center; padding: 20px; border-radius: 10px; background-color: #f0f2f6;'>
                                <h1 style='font-size: 48px; margin: 0;'>{dominant_icon}</h1>
                                <h2 style='color: #333; margin: 10px 0;'>{dominant_emotion.title()}</h2>
                                <h3 style='color: #666; margin: 0;'>Confidence: {dominant_score:.3f}</h3>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Text summary
                        st.subheader("📋 Analysis Summary")
                        st.info(f"""
                        The text analysis reveals **{dominant_emotion}** as the dominant emotion with a confidence score of **{dominant_score:.3f}**. 
                        This indicates the text carries strong emotional content leaning towards **{dominant_emotion}**.
                        """)
            
            else:
                if st.button("🔍 Analyze Emotion", type="primary"):
                    st.warning("⚠️ Please enter some text to analyze.")
        
        with col2:
            st.subheader("ℹ️ About This App")
            st.markdown("""
            This application uses **IBM Watson Natural Language Understanding** to detect emotions in text.
            
            **Supported Emotions:**
            - 😊 **Joy**: Happiness, pleasure, satisfaction
            - 😢 **Sadness**: Unhappiness, sorrow, grief
            - 😠 **Anger**: Frustration, rage, annoyance
            - 😨 **Fear**: Anxiety, worry, nervousness
            - 🤢 **Disgust**: Revulsion, distaste, aversion
            
            **How to use:**
            1. Enter your IBM Watson API credentials
            2. Type or select text to analyze
            3. Click 'Analyze Emotion'
            4. View detailed emotion analysis
            """)
            
            # Quick stats (if we had historical data)
            st.subheader("📈 Quick Stats")
            st.metric("Emotions Detected", "5")
            st.metric("Analysis Confidence", "High")
            st.metric("Response Time", "< 2s")
    
    else:
        st.warning("""
        ⚠️ **Please configure your IBM Watson credentials:**
        1. Get your API key from IBM Cloud
        2. Enter your Service URL
        3. Start analyzing emotions!
        """)
        
        # Instructions for getting credentials
        with st.expander("🔧 How to get IBM Watson credentials"):
            st.markdown("""
            1. Go to [IBM Cloud](https://cloud.ibm.com)
            2. Create a Natural Language Understanding service
            3. Get your API key and Service URL from the service credentials
            4. Enter them in the sidebar
            """)

if __name__ == "__main__":
    main()