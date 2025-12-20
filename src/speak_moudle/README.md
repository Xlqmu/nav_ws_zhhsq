# Speak Module

这是一个用于文本转语音 (TTS) 的 ROS 1 功能包。它封装了百度翻译的 TTS 接口，并包含了一些反爬虫机制 (Anti-Ban) 以提高稳定性。

## 功能

- 将文本转换为语音并播放。
- 自动查找 USB 音频设备。
- 随机化 User-Agent 和 Cookie 以避免被封禁。

## 依赖

- Python 3
- `requests`
- `aplay` (Linux ALSA 工具)

## 接口

### Python API

```python
from speak_moudle import speak

# 播放语音
result = speak("你好，世界")
print(result)
```

### 返回值

函数返回一个字典：

```python
{
    "success": bool,  # 是否成功
    "message": str    # 状态信息或错误描述
}
```
