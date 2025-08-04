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

st.set_page_config(page_title="Email Spam Classifier", layout="wide")
st.title("📧 Email Spam Classifier")
st.markdown("Perform EDA and classify emails as **Spam** or **Not Spam**.")

@st.cache_data
def load_data():
    df = pd.read_csv("email_classification_dataset.csv")
    df.columns = [col.lower().strip() for col in df.columns]

    # Auto-detect text column
    text_col_candidates = ['text', 'message', 'email', 'content']
    text_col = next((col for col in text_col_candidates if col in df.columns), None)

    if not text_col or 'label' not in df.columns:
        st.stop()
        raise ValueError("CSV must contain a 'label' column and a text column like 'text', 'message', or 'email'.")

    df.rename(columns={text_col: 'text'}, inplace=True)
    return df

df = load_data()

st.sidebar.markdown("### 📄 Column Names")
st.sidebar.write(df.columns.tolist())

st.subheader("🔍 Preview of Dataset")
st.dataframe(df.head())

st.subheader("📊 Dataset Summary")
st.write(df.describe(include='all'))

st.subheader("📈 Spam vs Ham Count")
fig1, ax1 = plt.subplots()
sns.countplot(data=df, x='label', palette='Set2', ax=ax1)
st.pyplot(fig1)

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

X = df['text']
y = df['label'].map({'ham': 0, 'spam': 1})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)

st.subheader("✅ Model Accuracy")
st.write(f"Accuracy on Test Data: **{accuracy:.2f}**")

st.subheader("📉 Confusion Matrix")
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
fig2, ax2 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
st.pyplot(fig2)

st.subheader("📋 Classification Report")
report = classification_report(y_test, y_pred, target_names=["Ham", "Spam"])
st.text(report)

st.subheader("✉️ Classify Your Own Email")
email_input = st.text_area("Enter email content:")
if st.button("Classify"):
    if email_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        result = model.predict([email_input])[0]
        label = "🚫 Spam" if result == 1 else "✅ Not Spam"
        st.success(f"Prediction: **{label}**")

st.markdown("---")
st.markdown("Made with ❤️ using Streamlit | Author: *Your Name Here*")
