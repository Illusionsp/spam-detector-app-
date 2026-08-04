import streamlit as st
import joblib
import string
import os

st.set_page_config(page_title="Spam Detector", page_icon="🛡️", layout="centered")

ENGLISH_STOP_WORDS = set([
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
])

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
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
