import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import sys
import os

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
    """Lowercases, removes punctuation and stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)

def main():
    print("Loading dataset...")
    df = pd.read_csv('/home/as/spam detection/spam-detector/spam_dataset.csv', encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    
    print("Performing EDA (dropping duplicates/missing values)...")
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    
    print("Cleaning text data...")
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    print("Vectorizing text (TF-IDF)...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['cleaned_message']).toarray()
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and vectorizer...")
    joblib.dump(model, '/home/as/spam detection/spam-detector/spam_classifier_model.pkl')
    joblib.dump(tfidf, '/home/as/spam detection/spam-detector/tfidf_vectorizer.pkl')
    print("Training complete! Files saved: 'spam_classifier_model.pkl', 'tfidf_vectorizer.pkl'")

if __name__ == "__main__":
    main()
