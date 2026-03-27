#!/usr/bin/env python3
"""
简易多模态推理框架
使用千问API分析小黄人视频片段
"""
import os
import json
import cv2
from pathlib import Path

# 导入OpenAI客户端
from openai import OpenAI

# 配置
API_KEY = os.getenv("DASHSCOPE_API_KEY") # 替换为你的阿里云API密钥
API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen-plus"  # 千问语言模型

def extract_frame(video_path, output_path):
    """从视频中提取第一帧"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"无法打开视频: {video_path}")
    
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise Exception(f"无法读取视频帧: {video_path}")
    
    cv2.imwrite(output_path, frame)
    cap.release()
    return output_path

def encode_image(image_path):
    """将图像编码为base64"""
    import base64
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def analyze_clip(clip_id, video_path, context=""):
    """分析单个视频片段"""
    # 提取视频第一帧
    temp_frame = f"temp_{clip_id}.jpg"
    try:
        frame_path = extract_frame(video_path, temp_frame)
        print(f"Extracted frame: {frame_path}")
    except Exception as e:
        return f"Error extracting frame: {str(e)}"
    
    try:
        # 使用OpenAI兼容模式调用千问API
        print("Trying Qwen API (OpenAI compatible)...")
        
        # 构建Prompt
        print("Building prompt...")
        # 使用字符串拼接避免format方法的大括号问题
        prompt = """
# 角色
你是一位精通情绪分类法与临床心理学的动画分析专家。

# 任务
分析所提供的小黄人原子片段。请忽略其语音的字面意思，重点分析其"非言语表达（Vocal Bursts）"与"肢体动作"。

# 输入上下文
- [前置剧情]: """ + context + """
- [声学参考]: （音频特征分析待添加）

# 标注准则（四元组定义）
1. **Action (动作)**: 描述物理层面的原子动作（如：耸肩、歪头、缩身）。
2. **Emotion (情绪)**: 必须从以下 [Hume AI 标签集] 中选择最符合的 1-3 个标签，并给出置信度分数（0-1）。
   [标签集]: Admiration, Adoration, Amusement, Anger, Anxiety, Awe, Awkwardness, Boredom, Calmness, Confusion, Contempt, Contentment, Craving, Desire, Determination, Disappointment, Disgust, Distress, Doubt, Ecstasy, Elation, Embarrassment, Empathic Pain, Envy, Excitement, Fear, Guilt, Horror, Interest, Joy, Love, Nostalgia, Pain, Patience, Pride, Realization, Relief, Romance, Sadness, Satisfaction, Shame, Surprise (惊奇-正向), Surprise (惊奇-负向), Sympathy, Tiredness, Triumph.
3. **Intent (意图)**: 结合前置剧情，推断其心理防御机制（如：Denial-否定、Regression-退行、Displacement-情感转移）。
4. **Audio (声音表现)**: 描述发声的质感（如：粗糙、清脆、带有鼻音）。

# 输出格式 (严格 JSON)
请输出以下格式的JSON，将clip_id替换为实际值：
{
  "clip_id": "minion_001",
  "analysis": {
    "action": "描述具体的动作细节",
    "emotion": [
      {"label": "Amusement", "score": 0.85},
      {"label": "Awkwardness", "score": 0.42}
    ],
    "intent": "推测的心理防御标签及简述原因",
    "audio": "声学特征的直观描述"
  }
}
"""
        print(f"Prompt built successfully, length: {len(prompt)}")

        # 编码图像
        print("Encoding image...")
        base64_image = encode_image(frame_path)
        print(f"Image encoded successfully, length: {len(base64_image[:100])}...")

        # 使用OpenAI客户端调用API
        print("Building OpenAI client...")
        client = OpenAI(
            api_key=API_KEY,
            base_url=API_URL,
        )
        print("Client built successfully")

        # 发送请求
        print("Sending request...")
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {'role': 'system', 'content': 'You are a helpful assistant.'},
                {'role': 'user', 'content': prompt}
            ]
        )
        
        # 获取结果
        analysis = completion.choices[0].message.content
        print(f"Analysis content: {analysis[:200]}...")
    except Exception as e:
        analysis = f"Error: {str(e)}"
    finally:
        # 清理临时文件
        if os.path.exists(temp_frame):
            os.remove(temp_frame)

    return analysis

def main():
    """主函数"""
    # 分析第一个视频片段
    clip_id = "minion_003"
    video_path = "preprocessing_output_v6/minions_20260327_105317/video_clips/minions_scene_003_split_00.mp4"
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    
    print(f"Analyzing clip: {clip_id}")
    print(f"Video path: {video_path}")
    
    result = analyze_clip(clip_id, video_path)
    print("Analysis result:")
    print(result)
    
    # 保存结果
    output_file = f"analysis_{clip_id}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(result)
    print(f"Result saved to {output_file}")

if __name__ == "__main__":
    main()