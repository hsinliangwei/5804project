from googletrans import Translator

def detect_language(text):
    """判斷輸入語言（中文或英文）"""
    for ch in text:
        if '\u4e00' <= ch <= '\u9fff':  # 中文範圍
            return 'zh-TW'
    return 'en'

def translate_text(text):
    translator = Translator()
    src = detect_language(text)
    dest = 'en' if src.startswith('zh') else 'zh-TW'

    result = translator.translate(text, src=src, dest=dest)
    print(f"\n🌏 原文 ({src}): {text}")
    print(f"💬 翻譯 ({dest}): {result.text}\n")

def main():
    print("=== 🌐 中英互譯小程式 ===")
    print("輸入文字後按 Enter（輸入 'exit' 離開）")
    while True:
        text = input("\n輸入要翻譯的文字：").strip()
        if text.lower() == 'exit':
            print("👋 再見！")
            break
        if not text:
            continue
        translate_text(text)

if __name__ == "__main__":
    main()