import streamlit as st
from transformers import MarianMTModel, MarianTokenizer
from langdetect import detect
import language_tool_python

# ------------------------
# 模型對應表
# ------------------------
MODEL_MAP = {
    ('zh', 'en'): 'Helsinki-NLP/opus-mt-zh-en',
    ('en', 'zh'): 'Helsinki-NLP/opus-mt-en-zh',
    ('en', 'ko'): 'Helsinki-NLP/opus-mt-en-ko',
    ('ko', 'en'): 'Helsinki-NLP/opus-mt-ko-en'
}

# ------------------------
# 拼字檢查與學術詞彙強化
# ------------------------
tool = language_tool_python.LanguageTool('en-US')

def academic_preprocess(text, lang):
    if lang == 'en':
        # 拼字檢查
        matches = tool.check(text)
        corrected_text = language_tool_python.utils.correct(text, matches)
        # 學術詞彙補強
        corrections = {
            "hw": "homework",
            "prof": "professor",
            "uni": "university",
            "assignment": "course assignment",
            "exam": "academic test"
        }
        for k, v in corrections.items():
            corrected_text = corrected_text.replace(k, v)
        return corrected_text
    else:
        return text

# ------------------------
# 載入模型
# ------------------------
@st.cache_resource
def load_model(src, tgt):
    model_name = MODEL_MAP.get((src, tgt))
    if not model_name:
        st.error(f"❌ 不支援 {src} → {tgt} 的翻譯。")
        return None, None
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    return model, tokenizer

# ------------------------
# 翻譯函式
# ------------------------
def translate_text(text, src, tgt):
    model, tokenizer = load_model(src, tgt)
    if not model:
        return ""
    inputs = tokenizer([text], return_tensors="pt", padding=True)
    translated = model.generate(**inputs)
    return tokenizer.decode(translated[0], skip_special_tokens=True)

# ------------------------
# 中韓翻譯經英文中介
# ------------------------
def translate_via_intermediate(text, src, tgt):
    if (src == 'zh' and tgt == 'ko'):
        intermediate = translate_text(text, 'zh', 'en')
        final = translate_text(intermediate, 'en', 'ko')
        return final
    elif (src == 'ko' and tgt == 'zh'):
        intermediate = translate_text(text, 'ko', 'en')
        final = translate_text(intermediate, 'en', 'zh')
        return final
    else:
        return translate_text(text, src, tgt)

# ------------------------
# Streamlit UI
# ------------------------
st.set_page_config(page_title="🎓 Student Multilingual Chatbot", layout="centered")
st.title("🎓 Student-Oriented Multilingual Chatbot")
st.write("Translate between **English**, **Chinese**, and **Korean** for academic & daily communication.")

text = st.text_area("✏️ 輸入文字：")
if text:
    src_lang = detect(text)
    st.write(f"🔍 偵測語言：**{src_lang}**")

target_lang = st.selectbox("🌐 選擇目標語言：", ["en", "zh", "ko"], index=0)

if st.button("🚀 翻譯"):
    with st.spinner("Processing..."):
        text_preprocessed = academic_preprocess(text, src_lang)
        output = translate_via_intermediate(text_preprocessed, src_lang, target_lang)
        st.success("💬 翻譯結果：")
        st.write(output)