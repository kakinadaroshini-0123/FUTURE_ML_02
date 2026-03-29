"""
SUPPORT TICKET CLASSIFICATION AND PRIORITY PREDICTION
Machine Learning Task 2 (2026) - Future Interns

A simple ML system to classify support tickets and predict priority levels.
"""

import pandas as pd
import string
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report


# ==========================================================================
# STEP 1: LOAD DATA
# ==========================================================================
def load_data(filepath):
    """Load support tickets from CSV file."""
    print("=" * 70)
    print("STEP 1: Loading Support Tickets Dataset")
    print("=" * 70)
    df = pd.read_csv(filepath)
    print(f"[v] Dataset loaded successfully!")
    print(f"  Total tickets: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    print(f"\nFirst 5 records:")
    print(df.head())
    print()
    return df


# ==========================================================================
# STEP 2: PREPROCESS TEXT
# ==========================================================================
def preprocess_text(text):
    """
    Clean and preprocess text:
    - Convert to lowercase
    - Remove punctuation
    - Remove extra whitespace
    """
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join(text.split())
    return text


def clean_data(df):
    """Apply preprocessing to all tickets."""
    print("=" * 70)
    print("STEP 2: Text Preprocessing")
    print("=" * 70)
    df = df.copy()
    df['text'] = df['text'].apply(preprocess_text)
    print("[v] Text preprocessing completed!")
    print()
    return df


# ==========================================================================
# STEP 3: EXTRACT FEATURES USING TF-IDF
# ==========================================================================
def extract_features(X_train, X_test):
    """Convert text data into numerical features using TF-IDF vectorization."""
    print("=" * 70)
    print("STEP 3: Feature Extraction (TF-IDF Vectorization)")
    print("=" * 70)
    
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"[v] Feature extraction completed!")
    print(f"  Number of features: {X_train_tfidf.shape[1]}")
    print(f"  Training samples: {X_train_tfidf.shape[0]}")
    print(f"  Test samples: {X_test_tfidf.shape[0]}")
    print()
    
    return X_train_tfidf, X_test_tfidf, vectorizer


# ==========================================================================
# STEP 4: TRAIN MODEL
# ==========================================================================
def train_model(X_train, y_train):
    """Train Multinomial Naive Bayes classifier."""
    print("=" * 70)
    print("STEP 4: Training Classification Model")
    print("=" * 70)
    
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    print(f"[v] Model training completed!")
    print(f"  Algorithm: Multinomial Naive Bayes")
    print(f"  Categories: {list(model.classes_)}")
    print()
    
    return model


# ==========================================================================
# STEP 5: EVALUATE MODEL
# ==========================================================================
def evaluate_model(model, X_test, y_test):
    """Evaluate model using accuracy, precision, and recall."""
    print("=" * 70)
    print("STEP 5: Model Evaluation")
    print("=" * 70)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"[v] Model Performance Metrics:")
    print(f"  Accuracy:  {accuracy:.2%}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print()
    
    print("Classification Report:")
    print("-" * 70)
    print(classification_report(y_test, y_pred, zero_division=0))
    
    return accuracy, precision, recall


# ==========================================================================
# STEP 6: PREDICT CATEGORY
# ==========================================================================
def predict_category(model, vectorizer, sample_text):
    """Predict category for a new ticket."""
    cleaned_text = preprocess_text(sample_text)
    sample_tfidf = vectorizer.transform([cleaned_text])
    prediction = model.predict(sample_tfidf)[0]
    proba = model.predict_proba(sample_tfidf)[0]
    return prediction, proba


# ==========================================================================
# STEP 7: SIMPLE RULE-BASED PRIORITY
# ==========================================================================
def predict_priority(text):
    """
    Predict priority based on keywords:
    - High: "not working", "failed", "crashing"
    - Medium: "slow"
    - Low: others
    """
    text_lower = text.lower()
    
    high_keywords = ['not working', 'failed', 'crashing', 'down', 'error', 'cannot', 'lost']
    for keyword in high_keywords:
        if keyword in text_lower:
            return 'high'
    
    medium_keywords = ['slow', 'lag', 'delayed']
    for keyword in medium_keywords:
        if keyword in text_lower:
            return 'medium'
    
    return 'low'


# ==========================================================================
# STEP 8: MAIN EXECUTION
# ==========================================================================
def main():
    """Main pipeline."""
    try:
        # Load data
        df = load_data('tickets.csv')
        
        # Clean data
        df = clean_data(df)
        
        # Generate visualization
        category_counts = df['category'].value_counts()
        plt.figure(figsize=(8, 5))
        plt.bar(category_counts.index, category_counts.values, color='steelblue')
        plt.xlabel('Category', fontsize=12)
        plt.ylabel('Number of Tickets', fontsize=12)
        plt.title('Support Ticket Distribution by Category', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('category_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Prepare features and labels
        X = df['text']
        y = df['category']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print("=" * 70)
        print("DATA SPLIT")
        print("=" * 70)
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples:  {len(X_test)}")
        print()
        
        # Extract features
        X_train_tfidf, X_test_tfidf, vectorizer = extract_features(X_train, X_test)
        
        # Train model
        model = train_model(X_train_tfidf, y_train)
        
        # Evaluate model
        accuracy, precision, recall = evaluate_model(model, X_test_tfidf, y_test)
        
        # =======================================================================
        # STEP 6: SAMPLE PREDICTION
        # =======================================================================
        print("=" * 70)
        print("STEP 6: Sample Prediction")
        print("=" * 70)
        
        sample_ticket = "My payment is not working"
        print(f"Sample ticket: \"{sample_ticket}\"")
        print()
        
        # Predict category
        predicted_category, probabilities = predict_category(model, vectorizer, sample_ticket)
        
        # Predict priority
        predicted_priority = predict_priority(sample_ticket)
        
        # Display results
        print("Prediction Results:")
        print("-" * 70)
        print(f"  Predicted Category: {predicted_category.upper()}")
        print(f"  Predicted Priority: {predicted_priority.upper()}")
        print()
        
        # Display probabilities
        print("Category Probabilities:")
        for i, category in enumerate(sorted(model.classes_)):
            prob = probabilities[list(model.classes_).index(category)]
            print(f"  {category:12s}: {prob * 100:5.1f}%")
        print()
        
        # =======================================================================
        # FINAL SUMMARY
        # =======================================================================
        print("=" * 70)
        print("PROJECT SUMMARY")
        print("=" * 70)
        print(f"[v] Total tickets processed: {len(df)}")
        print(f"[v] Model accuracy: {accuracy:.2%}")
        print(f"[v] Sample ticket classified as: {predicted_category} (Priority: {predicted_priority})")
        print("=" * 70)
        print()
        
        return model, vectorizer
        
    except Exception as e:
        print(f"\n[!] Error: {str(e)}")
        print("Please ensure 'tickets.csv' is in the same directory as app.py")
        return None, None


# ==========================================================================
# ENTRY POINT
# ==========================================================================
if __name__ == "__main__":
    main()
