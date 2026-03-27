# 视频预处理工具使用指南

本项目提供了完整的视频预处理工具链，包括：

- 视频场景切分（PySceneDetect）
- 音轨分离（Demucs / FFmpeg）
- 视频帧提取
- 完整预处理流水线

## 安装依赖

首先安装所需的 Python 包：

```bash
pip install -r requirements.txt
```

### 可选：安装 Demucs（推荐用于高质量音频分离）

```bash
pip install demucs
```

## 工具概览

| 工具脚本 | 功能 | 位置 |
|---------|------|------|
| `split_video.py` | 视频场景切分 | `tools/` |
| `separate_audio.py` | 音轨分离 | `tools/` |
| `preprocess_video.py` | 完整预处理流水线 | `tools/` |

---

## 1. 视频切分工具

### 使用 PySceneDetect 进行场景检测

```bash
python tools/split_video.py \
    --video test_video/test_01.mp4 \
    --output output_clips \
    --mode scene \
    --threshold 27.0 \
    --min-dur 3.0 \
    --max-dur 5.0
```

**参数说明：**
- `--video, -v`: 输入视频路径
- `--output, -o`: 输出目录（默认：`output_clips`）
- `--mode, -m`: 切分模式
  - `scene`: 基于场景检测（PySceneDetect）
  - `time`: 固定时间间隔
- `--threshold, -t`: 场景检测阈值（默认 27.0，适用于动画片）
- `--min-dur`: 最小片段时长（秒，默认 3.0）
- `--max-dur`: 最大片段时长（秒，默认 5.0）

### 使用固定时间间隔切分

```bash
python tools/split_video.py \
    --video test_video/test_01.mp4 \
    --output output_clips \
    --mode time \
    --interval 4.0
```

---

## 2. 音轨分离工具

### 使用 Demucs（推荐，高质量）

```bash
python tools/separate_audio.py \
    --video test_video/test_01.mp4 \
    --output processed_audio \
    --model htdemucs
```

### 使用 FFmpeg（基础分离）

如果 Demucs 不可用：

```bash
python tools/separate_audio.py \
    --video test_video/test_01.mp4 \
    --output processed_audio \
    --use-ffmpeg
```

**参数说明：**
- `--video, -v`: 输入视频路径
- `--output, -o`: 输出目录（默认：`processed_audio`）
- `--model, -m`: Demucs 模型名称（默认：`htdemucs`）
- `--use-ffmpeg`: 强制使用 FFmpeg 而非 Demucs

**输出文件：**
- `original_audio.wav`: 原始提取的音频
- `vocals.wav`: 人声轨道
- `drums.wav`: 鼓点轨道
- `bass.wav`: 贝斯轨道
- `other.wav`: 其他背景音

---

## 3. 完整预处理流水线

一键完成视频切分、音频分离和帧提取：

```bash
python tools/preprocess_video.py \
    --video test_video/test_01.mp4 \
    --output preprocessing_output \
    --split-mode scene \
    --separate-audio \
    --extract-frames
```

**完整参数示例：**

```bash
python tools/preprocess_video.py \
    --video test_video/test_01.mp4 \
    --output preprocessing_output \
    --split-mode scene \
    --scene-threshold 27.0 \
    --min-clip-dur 3.0 \
    --max-clip-dur 5.0 \
    --separate-audio \
    --audio-model htdemucs \
    --extract-frames \
    --frame-interval 1.0 \
    --max-frames 30
```

**参数说明：**
- `--split-mode`: 切分模式（`scene`, `time`, `none`）
- `--scene-threshold`: 场景检测阈值
- `--min-clip-dur` / `--max-clip-dur`: 片段时长范围
- `--separate-audio`: 启用音频分离
- `--audio-model`: Demucs 模型
- `--use-ffmpeg-audio`: 使用 FFmpeg 进行音频分离
- `--extract-frames`: 启用帧提取
- `--frame-interval`: 帧提取间隔（秒）
- `--max-frames`: 最大提取帧数

**输出目录结构：**

```
preprocessing_output/
└── test_01_20240327_120000/
    ├── manifest.json          # 处理清单
    ├── video_clips/           # 切分后的视频片段
    ├── audio/                 # 分离后的音频
    └── frames/                # 提取的帧图像
```

---

## 4. 在代码中使用模块

### 视频场景切分

```python
from src.video_splitter import VideoSceneSplitter

splitter = VideoSceneSplitter()

# 检测场景
scenes = splitter.detect_scenes_pyscenedetect(
    "test_video/test_01.mp4",
    threshold=27.0
)

# 切分视频
clips = splitter.split_by_scenes(
    "test_video/test_01.mp4",
    "output_clips",
    scenes,
    min_duration=3.0,
    max_duration=5.0
)
```

### 音轨分离

```python
from src.audio_separator import AudioSeparator

separator = AudioSeparator(model="htdemucs")

# 完整处理流程
result = separator.process_video(
    "test_video/test_01.mp4",
    "processed_audio",
    use_demucs=True
)

print(f"人声轨道: {result['separated_tracks']['vocals']}")
```

---

## 工作流程建议

### 对于小黄人动画视频：

1. **手动尝试（可选）**：
   - 使用剪映/PR 手动切分 2 分钟片段
   - 作为基准参考

2. **使用 PySceneDetect**：
   ```bash
   python tools/split_video.py --video your_video.mp4 --mode scene --threshold 27.0
   ```
   - 动画片推荐 threshold: 25-30
   - 比较自动切分与手动切分结果

3. **音频分离**：
   - 优先使用剪映等剪辑软件的人声音轨分离功能
   - 如需代码处理：
     ```bash
     python tools/separate_audio.py --video your_video.mp4
     ```

4. **完整预处理**：
   ```bash
   python tools/preprocess_video.py --video your_video.mp4
   ```

---

## 常见问题

### Q: PySceneDetect 对动画片效果如何？
A: 动画片场景切换通常比较明显，使用 threshold 25-30 效果较好。可以先小片段测试调整参数。

### Q: Demucs 不维护了，还能用吗？
A: 虽然不再维护，但目前仍然可用。建议优先考虑剪辑软件（剪映/PR）的人声分离功能，效果通常更好且更易用。

### Q: 如何只提取视频帧不做其他处理？
A: 使用 `--split-mode none` 参数：
```bash
python tools/preprocess_video.py --video video.mp4 --split-mode none --extract-frames
```
