#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import re
import subprocess
import requests
import urllib.parse
import time
import random
import string

class AntiBanSpeaker:
    def __init__(self):
        self.device_address = self.find_usb_device()
        # 基础 User-Agent 池
        self.ua_list = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36"
        ]

    def find_usb_device(self):
        try:
            res = subprocess.check_output(['aplay', '-l'], text=True)
            for line in res.split('\n'):
                if "USB" in line and "card" in line:
                    match = re.search(r'card (\d+):', line)
                    if match:
                        return f"plughw:{match.group(1)},0"
            return None
        except:
            return None

    def _get_random_headers(self):
        """核心：每次生成随机的身份信息"""
        # 1. 随机生成一个 32 位的 ID
        random_id = ''.join(random.choices(string.ascii_uppercase + string.digits, k=32))
        
        # 2. 构造动态 Cookie
        cookie = f"BAIDUID={random_id}:FG=1;"
        
        return {
            "User-Agent": random.choice(self.ua_list),
            "Referer": "https://fanyi.baidu.com/",
            "Cookie": cookie
        }

    def speak(self, text):
        if not text: 
            return {"success": False, "message": "Text is empty"}
        
        encoded_text = urllib.parse.quote(text)
        
        # 百度翻译接口
        url = f"https://fanyi.baidu.com/gettts?lan=zh&text={encoded_text}&spd=5&source=web"
        
        # 获取全新的随机身份
        headers = self._get_random_headers()
        
        print(f"⚡ [防封请求] {text}...")
        
        try:
            # 增加一点点随机延迟，模拟真人操作 (0.1秒 - 0.3秒)
            time.sleep(random.uniform(0.1, 0.3))
            
            r = requests.get(url, headers=headers, stream=True, timeout=5)
            
            if r.status_code == 200:
                # 防伪检测
                first_chunk = next(r.iter_content(chunk_size=1024), None)
                if not first_chunk or b'{"err' in first_chunk[:50] or b'<html' in first_chunk[:50]:
                    print("❌ 被拦截：服务器返回了错误信息。")
                    return {"success": False, "message": "Blocked by server"}

                # 启动播放管道
                ffmpeg_cmd = ['ffmpeg', '-i', 'pipe:0', '-f', 'wav', '-loglevel', 'quiet', '-']
                ffmpeg = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                
                aplay_cmd = ['aplay', '-q']
                if self.device_address:
                    aplay_cmd = ['aplay', '-D', self.device_address, '-q']
                
                player = subprocess.Popen(aplay_cmd, stdin=ffmpeg.stdout)
                
                try:
                    ffmpeg.stdin.write(first_chunk)
                    for chunk in r.iter_content(chunk_size=4096):
                        if chunk:
                            ffmpeg.stdin.write(chunk)
                except BrokenPipeError:
                    pass
                
                if ffmpeg.stdin: ffmpeg.stdin.close()
                ffmpeg.wait()
                player.wait()
                
                return {"success": True, "message": "Speech completed"}
                
            elif r.status_code == 503:
                print("⚠️ 503 警告：频率过快，正在自动切换 ID 重试...")
                time.sleep(1)
                return self.speak(text) # 递归重试一次
            else:
                print(f"❌ 网络错误: {r.status_code}")
                return {"success": False, "message": f"Network error: {r.status_code}"}

        except Exception as e:
            print(f"❌ 异常: {e}")
            return {"success": False, "message": f"Exception: {e}"}

# 全局单例变量
_global_speaker = None

def speak(text):
    """
    对外暴露的模块级函数，使用单例模式调用 AntiBanSpeaker。
    其他模块可以直接 import speak，然后调用 speak.speak("内容")
    :return: 字典 {'success': bool, 'message': str}
    """
    global _global_speaker
    if _global_speaker is None:
        _global_speaker = AntiBanSpeaker()
    return _global_speaker.speak(text)

if __name__ == "__main__":
    # 模块测试
    speak("身份伪装模块已启动。")
    speak("正在尝试绕过频率限制。")
    speak("测试连续播报，看看还会不会封号。")
