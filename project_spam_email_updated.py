import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

# Set Streamlit page config
st.set_page_config(page_title="Email Spam Classifier", layout="wide")

# Title
st.title("📧 Email Spam Classifier")
st.markdown("This app performs EDA and classifies emails into **Spam** or **Not Spam**.")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("email_classification_dataset.csv")
    return df

df = load_data()

# Display dataset
st.subheader("🔍 Raw Dataset")
st.dataframe(df.head())

# Data preprocessing
st.subheader("📊 Data Summary")
st.write(df.describe(include='all'))

# Label distribution
st.subheader("📈 Label Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(data=df, x='label', palette='Set2', ax=ax1)
st.pyplot(fig1)

# Word Clouds
def generate_wordcloud(data, title):
    text = " ".join(data)
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.subheader(title)
    st.pyplot(fig)

generate_wordcloud(df[df['label'] == 'spam']['text'], "☁️ WordCloud for Spam Emails")
generate_wordcloud(df[df['label'] == 'ham']['text'], "☁️ WordCloud for Ham (Not Spam) Emails")

# Train/test split
X = df['text']
y = df['label'].map({'ham': 0, 'spam': 1})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build a simple pipeline
model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)

st.subheader("✅ Model Performance")
st.write(f"Model Accuracy: **{accuracy:.2f}**")

# Confusion matrix
st.subheader("📉 Confusion Matrix")
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
fig2, ax2 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
st.pyplot(fig2)

# Classification report
st.subheader("📝 Classification Report")
st.text(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

# Custom email classification
st.subheader("✉️ Try Your Own Email")
user_input = st.text_area("Enter your email content here:")
if st.button("Classify"):
    prediction = model.predict([user_input])[0]
    label = "Spam 🚫" if prediction == 1 else "Not Spam ✅"
    st.success(f"Prediction: **{label}**")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit | Author: *Your Name Here*")
