# app.py

from flask import Flask, render_template, request
import ollama
import re # นำเข้าโมดูล regular expression เพื่อใช้แยกคำตอบ

app = Flask(__name__)

# กำหนดชื่อโมเดล AI ที่ใช้
MODEL_NAME = "gemma3:4b"

# Prompt ที่ออกแบบมาเพื่อให้ได้คำตอบที่สั้นและตรงประเด็น
prompt_template = """
[System Instructions]
You are an expert in sentiment analysis. Your task is to analyze the sentiment of a sentence and classify it as positive, neutral, or negative.

[Instructions]
- If the sentiment is positive, you must conclude with "green".
- If the sentiment is neutral, you must conclude with "neutral".
- If the sentiment is negative, you must conclude with "red".

[Thought Process]
Analyze the user's sentence and write out your reasoning and thought process step-by-step. Start your thought process with the tag "<think>" and end with "</think>".

[User Query]
- Sentence: {user_input}

[Response Format]
Follow the structure of your thought process first, and then provide your final one-word sentiment at the very end. Your response should contain both the thought process and the final one-word sentiment.
"""

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment_result = None
    image_src = None
    full_response_text = None # ตัวแปรใหม่สำหรับเก็บข้อความเต็ม

    if request.method == "POST":
        user_input = request.form["user_input"]
        
        formatted_prompt = prompt_template.format(user_input=user_input)
        
        try:
            response_stream = ollama.chat(
                model=MODEL_NAME,
                messages=[{'role': 'user', 'content': formatted_prompt}],
                stream=True
            )
            
            full_response = ""
            for chunk in response_stream:
                full_response += chunk['message']['content']
            
            full_response_text = full_response.strip()

            # ใช้ Regular Expression เพื่อดึงคำตอบที่ต้องการ
            match = re.search(r'\b(green|red|neutral)\b', full_response_text, re.IGNORECASE)
            
            if match:
                sentiment_result = match.group(0).lower()
                
                # กำหนดที่อยู่รูปภาพตามผลลัพธ์ที่ได้จาก regex
                if sentiment_result == "green":
                    image_src = "/static/green.png"
                elif sentiment_result == "red":
                    image_src = "/static/red.png"
                elif sentiment_result == "neutral":
                    image_src = "/static/neutral.png"
                else:
                    image_src = None
                    sentiment_result = "ไม่สามารถระบุความรู้สึกได้"
            else:
                image_src = None
                sentiment_result = "ไม่สามารถระบุความรู้สึกได้"

        except Exception as e:
            full_response_text = f"เกิดข้อผิดพลาด: {e}"
            image_src = None
            sentiment_result = None

    # ส่งทั้งข้อความเต็ม, ผลลัพธ์ความรู้สึก และที่อยู่รูปภาพ
    return render_template("index.html", full_response_text=full_response_text, sentiment=sentiment_result, image_src=image_src)

if __name__ == "__main__":
    app.run(debug=True)
