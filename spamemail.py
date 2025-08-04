import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

# Step 1: Load the dataset
file_path = "C:/Users/HP/OneDrive/Desktop/project/spam_dataset.csv"  # Make sure your file name and extension are correct

if not os.path.exists(file_path):
    print("❌ Dataset not found. Please check the file path.")
    exit()

df = pd.read_csv(file_path)

# Step 2: Encode labels (spam = 1, ham = 0)
df['Label'] = df['Label'].map({'ham': 0, 'spam': 1})

# Step 3: Feature extraction (Bag of Words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['Email_Text'])
y = df['Label']

# Step 4: Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 6: Evaluate model
y_pred = model.predict(X_test)
print("\n📊 Model Evaluation:")
print("✅ Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("🧮 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("📋 Classification Report:\n", classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

# Step 7: Define prediction function
def predict_email(text):
    text_transformed = vectorizer.transform([text])
    prediction = model.predict(text_transformed)[0]
    return "Spam 🚨" if prediction == 1 else "Ham ✅ (Not Spam)"

# Step 8: Loop for user input
print("\n🔍 Spam Detector is Ready! Type an email message to classify.")
print("Type 'exit' to quit.")

while True:
    user_input = input("\n✉️  Enter email text: ")
    if user_input.lower() == 'exit':
        print("👋 Exiting. Stay safe from spam!")
        break
    print("📌 Prediction:", predict_email(user_input))
