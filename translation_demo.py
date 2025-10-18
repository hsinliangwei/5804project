import streamlit as st
from transformers import MarianMTModel, MarianTokenizer
from langdetect import detect, DetectorFactory, LangDetectException

DetectorFactory.seed = 0  # 保證語言偵測穩定

# 支援語言對應
MODEL_MAP = {
    ('zh', 'en'): 'Helsinki-NLP/opus-mt-zh-en',
    ('en', 'zh'): 'Helsinki-NLP/opus-mt-en-zh',
    ('en', 'ko'): 'Helsinki-NLP/opus-mt-en-ko',
    ('ko', 'en'): 'Helsinki-NLP/opus-mt-ko-en',
    ('zh', 'ko'): 'Helsinki-NLP/opus-mt-zh-ko',
    ('ko', 'zh'): 'Helsinki-NLP/opus-mt-ko-zh'
}

@st.cache_resource(show_spinner=False)
def load_model(src, tgt):
    model_name = MODEL_MAP.get((src, tgt))
    if not model_name:
        return None, None
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    return model, tokenizer

def translate_text(text, src, tgt):
    model, tokenizer = load_model(src, tgt)
    if not model:
        return "❌ 不支援此語言對應翻譯"
    inputs = tokenizer([text], return_tensors="pt", padding=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)

def detect_language_safe(text):
    text = text.strip()
    if not text or len(text) < 3:
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"

# ---- Streamlit UI ----
st.set_page_config(page_title="🎓 Student Multilingual Chatbot", layout="centered")
st.title("🎓 Student-Oriented Multilingual Chatbot")
st.write("Translate between **English**, **Chinese**, and **Korean** for academic & daily communication.")

text = st.text_area("✏️ 輸入文字：")
target_lang = st.selectbox("🌐 選擇目標語言：", ["en", "zh", "ko"], index=0)

if st.button("🚀 翻譯"):
    src_lang = detect_language_safe(text)
    if src_lang == "unknown":
        st.error("❌ 無法偵測語言，請輸入更多文字。")
    else:
        st.write(f"🔍 偵測語言：**{src_lang}**")
        with st.spinner("Translating..."):
            output = translate_text(text, src_lang, target_lang)
            st.success("💬 翻譯結果：")
            st.write(output)