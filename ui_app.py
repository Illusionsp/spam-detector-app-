import streamlit as st
import joblib
import string
import nltk
from nltk.corpus import stopwords
import os

st.set_page_config(page_title="Spam Detector", page_icon="🛡️", layout="centered")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

@st.cache_resource
def load_models():
    model = joblib.load('spam_classifier_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer

def main():
    st.title("🛡️ Spam Email/SMS Detector")
    st.write("Paste an email or SMS message below to check if it's spam or ham (legitimate).")
    
    if not os.path.exists('spam_classifier_model.pkl') or not os.path.exists('tfidf_vectorizer.pkl'):
        st.error("Model files not found! Please run the training script (train.py) first to generate the models.")
        return
        
    model, vectorizer = load_models()
    
    user_input = st.text_area("Enter Message Here:", height=150)
    
    if st.button("Analyze Message", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            cleaned_input = clean_text(user_input)
            vectorized_input = vectorizer.transform([cleaned_input])
            prediction = model.predict(vectorized_input)[0]
            
            st.markdown("### Result:")
            if prediction == 'spam' or prediction == 1:
                st.error("🚨 Warning: This message is classified as **SPAM**.")
            else:
                st.success("✅ Good news: This message is classified as **HAM** (Legitimate).")

if __name__ == "__main__":
    main()
