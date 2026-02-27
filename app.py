import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ==========================================
# 1. SETUP & NLTK DOWNLOADS
# ==========================================
# Download necessary NLTK datasets safely
@st.cache_resource
def setup_nltk():
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('stopwords')
        nltk.download('wordnet')

setup_nltk()

# ==========================================
# 2. DATASET CREATION (Minimum 50 samples)
# ==========================================
# Load the dataset from the uploaded CSV file
try:
    df = pd.read_csv("fake_news_dataset_200.csv")
    
    # Convert string labels 'REAL' and 'FAKE' to 1 and 0
    df['label'] = df['label'].map({'REAL': 1, 'FAKE': 0})
    
    # Drop any rows with missing text or labels just to be safe
    df = df.dropna(subset=['text', 'label'])
    
except FileNotFoundError:
    st.error("Dataset 'fake_news_dataset_200.csv' not found. Please ensure it is in the same directory as app.py.")
    st.stop()

# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    1. Lowercasing
    2. Tokenization (via split after regex)
    3. Stopword Removal
    4. Lemmatization
    """
    # Lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    tokens = text.split()
    # Remove stopwords and Lemmatize
    processed_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    # Re-join into a single string
    return " ".join(processed_tokens)

# Apply preprocessing
df['clean_text'] = df['text'].apply(preprocess_text)

# ==========================================
# 4. MODEL IMPLEMENTATION (TF-IDF + LR)
# ==========================================
@st.cache_resource
def train_model(dataframe):
    # Train-test split to calculate accuracy
    X_train, X_test, y_train, y_test = train_test_split(
        dataframe['clean_text'], dataframe['label'], test_size=0.2, random_state=42
    )
    
    # Create Pipeline: TF-IDF -> Logistic Regression
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000)),
        ('clf', LogisticRegression())
    ])
    
    # Train the model
    model_pipeline.fit(X_train, y_train)
    
    # Calculate accuracy
    predictions = model_pipeline.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    
    # Retrain on full dataset for the app
    final_model = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000)),
        ('clf', LogisticRegression())
    ])
    final_model.fit(dataframe['clean_text'], dataframe['label'])
    
    return final_model, acc

model, accuracy = train_model(df)

# ==========================================
# 5. STREAMLIT APP UI
# ==========================================
st.set_page_config(page_title="Fake News Detector", page_icon="🕵️‍♂️", layout="centered")

st.title("🕵️‍♂️ Fake News Detector")
st.markdown("""
This Mini NLP Application analyzes news headlines/text to determine if they are **Real** or **Fake**. 
It addresses the societal problem of misinformation by using Machine Learning (TF-IDF & Logistic Regression).
""")

# Sidebar info
with st.sidebar:
    st.header("⚙️ Model Details")
    st.write(f"**Algorithm:** TF-IDF + Logistic Regression")
    st.write(f"**Dataset Size:** {len(df)} samples")
    st.write(f"**Test Accuracy:** {accuracy:.2%}")
    st.markdown("---")
    st.write("**Preprocessing applied:**")
    st.write("- Lowercasing\n- Regex Cleanup (Tokenization prep)\n- Stopword Removal\n- Lemmatization")

# User Input
st.subheader("Test the Model")
user_input = st.text_area("Paste a news headline or short article below:", height=150, 
                          placeholder="E.g., NASA successfully launched a new rover to explore Mars.")

if st.button("Predict 🚀"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # 1. Preprocess the user input
        cleaned_input = preprocess_text(user_input)
        
        # 2. Predict
        prediction = model.predict([cleaned_input])[0]
        probabilities = model.predict_proba([cleaned_input])[0]
        
        # 3. Display Results
        st.markdown("### Result:")
        if prediction == 1:
            st.success(f"✅ **REAL NEWS** (Confidence: {probabilities[1]:.2%})")
        else:
            st.error(f"🚨 **FAKE NEWS** (Confidence: {probabilities[0]:.2%})")
            
        with st.expander("See preprocessed text"):
            st.write(f"Original: *{user_input}*")
            st.write(f"Processed: *{cleaned_input}*")