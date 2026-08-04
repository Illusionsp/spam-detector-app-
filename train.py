import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Ensure NLTK stopwords are downloaded
nltk.download('stopwords')

def clean_text(text):
    """Lowercases, removes punctuation and stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def main():
    print("Loading dataset...")
    df = pd.read_csv('spam_dataset.csv', encoding='latin-1')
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
    joblib.dump(model, 'spam_classifier_model.pkl')
    joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
    print("Training complete! Files saved: 'spam_classifier_model.pkl', 'tfidf_vectorizer.pkl'")

if __name__ == "__main__":
    main()
