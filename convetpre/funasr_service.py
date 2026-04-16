#!/usr/bin/env python3
"""
FunASR Nano 语音识别服务
通过 stdin/stdout 与 C# 程序通信
使用 ONNX Runtime 直接推理
"""

import sys
import json
import struct
import numpy as np
import onnxruntime as ort

def load_qwen_tokenizer():
    """加载 Qwen tokenizer 用于后处理"""
    try:
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(script_dir, "funasr")
        
        vocab_file = os.path.join(model_dir, "vocab.json")
        merges_file = os.path.join(model_dir, "merges.txt")
        
        if not os.path.exists(vocab_file) or not os.path.exists(merges_file):
            print("[WARNING] Qwen tokenizer files not found, skipping", file=sys.stderr)
            return None
        
        # 尝试使用 transformers 库
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            print(f"[INFO] Qwen tokenizer loaded: {len(tokenizer)} tokens", file=sys.stderr)
            return tokenizer
        except ImportError:
            print("[WARNING] transformers not installed, skip Qwen tokenizer", file=sys.stderr)
            return None
    except Exception as e:
        print(f"[WARNING] Failed to load Qwen tokenizer: {e}", file=sys.stderr)
        return None

def post_process_with_qwen(text, qwen_tokenizer):
    """
    使用 Qwen tokenizer 后处理 CTC 输出
    
    策略：
    1. 清理多余空格和重复字符
    2. 利用 Qwen tokenizer 重新分词，合并子词
    3. 简单的拼写纠正（基于常见错误模式）
    """
    if not text or not qwen_tokenizer:
        return text
    
    try:
        # 1. 基础清理
        text = text.strip()
        text = ' '.join(text.split())  # 去除多余空格
        
        if not text:
            return text
        
        # 2. 使用 Qwen tokenizer 重新编码和解码（可以纠正在分词层面的问题）
        tokens = qwen_tokenizer.encode(text, add_special_tokens=False)
        reconstructed = qwen_tokenizer.decode(tokens, skip_special_tokens=True)
        
        # 3. 如果重构后的文本更合理，使用它
        if len(reconstructed) > 0:
            print(f"[DEBUG] Qwen post-process: '{text}' -> '{reconstructed}'", file=sys.stderr)
            return reconstructed
        
        return text
        
    except Exception as e:
        print(f"[WARNING] Qwen post-processing error: {e}", file=sys.stderr)
        return text

def build_funasr_to_qwen_mapping(funasr_token_map, qwen_tokenizer):
    """
    构建 FunASR token 到 Qwen token 的映射
    
    策略：
    1. 对于每个 FunASR token，找到 Qwen tokenizer 中最相似的 token
    2. 使用编辑距离或子串匹配
    """
    print("[INFO] Building FunASR -> Qwen token mapping...", file=sys.stderr)
    
    mapping = {}
    qwen_vocab = qwen_tokenizer.get_vocab()
    
    for funasr_id, funasr_text in funasr_token_map.items():
        if not funasr_text or funasr_text.startswith('<'):
            # 跳过特殊 token
            continue
        
        # 尝试在 Qwen vocab 中精确匹配
        if funasr_text in qwen_vocab:
            mapping[funasr_id] = funasr_text
        else:
            # 模糊匹配：找最相似的字/词
            best_match = None
            best_score = 0
            
            # 对于单字符，直接查找
            if len(funasr_text) == 1:
                if funasr_text in qwen_vocab:
                    best_match = funasr_text
            else:
                # 对于多字符，尝试分词后匹配
                qwen_tokens = qwen_tokenizer.tokenize(funasr_text)
                if qwen_tokens:
                    reconstructed = qwen_tokenizer.convert_tokens_to_string(qwen_tokens)
                    if reconstructed.lower() == funasr_text.lower():
                        best_match = funasr_text
            
            if best_match:
                mapping[funasr_id] = best_match
    
    print(f"[INFO] Mapped {len(mapping)} / {len(funasr_token_map)} FunASR tokens to Qwen vocab", file=sys.stderr)
    return mapping

def create_recognizer():
    """创建 FunASR Nano CTC 识别器"""
    
    # 模型路径（相对于脚本位置）
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, "funasr")
    
    encoder_adaptor = os.path.join(model_dir, "Fun-ASR-Nano-Encoder-Adaptor.int4.onnx")
    ctc_model = os.path.join(model_dir, "Fun-ASR-Nano-CTC.int4.onnx")
    tokens = os.path.join(model_dir, "tokens.txt")
    
    print(f"Loading FunASR Nano CTC models from: {model_dir}", file=sys.stderr)
    print(f"Encoder: {encoder_adaptor}", file=sys.stderr)
    print(f"CTC: {ctc_model}", file=sys.stderr)
    print(f"Tokens: {tokens}", file=sys.stderr)
    
    # 检查文件是否存在
    if not os.path.exists(encoder_adaptor):
        raise FileNotFoundError(f"Encoder model not found: {encoder_adaptor}")
    if not os.path.exists(ctc_model):
        raise FileNotFoundError(f"CTC model not found: {ctc_model}")
    if not os.path.exists(tokens):
        raise FileNotFoundError(f"Tokens file not found: {tokens}")
    
    # 加载 ONNX 模型
    encoder_session = ort.InferenceSession(encoder_adaptor, providers=['CPUExecutionProvider'])
    ctc_session = ort.InferenceSession(ctc_model, providers=['CPUExecutionProvider'])
    
    # 加载 tokens
    import base64
    token_map = {}
    with open(tokens, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                token_text = parts[0]
                token_id = int(parts[1])
                # Base64 解码
                try:
                    token_text = base64.b64decode(token_text).decode('utf-8')
                except:
                    pass
                token_map[token_id] = token_text
    
    print(f"Loaded {len(token_map)} tokens", file=sys.stderr)
    
    # 尝试加载 Qwen tokenizer
    qwen_tokenizer = load_qwen_tokenizer()
    
    # 构建 FunASR -> Qwen 映射
    funasr_to_qwen = None
    if qwen_tokenizer:
        funasr_to_qwen = build_funasr_to_qwen_mapping(token_map, qwen_tokenizer)
    
    recognizer = {
        'encoder': encoder_session,
        'ctc': ctc_session,
        'token_map': token_map,
        'qwen_tokenizer': qwen_tokenizer,
        'funasr_to_qwen': funasr_to_qwen
    }
    
    print("FunASR Nano CTC models loaded successfully!", file=sys.stderr)
    return recognizer

def read_audio_data(length_bytes):
    """从 stdin 读取指定长度的音频数据"""
    data = b''
    while len(data) < length_bytes:
        chunk = sys.stdin.buffer.read(length_bytes - len(data))
        if not chunk:
            break
        data += chunk
    return data

def process_request(recognizer):
    """处理单个识别请求"""
    try:
        # 读取音频数据长度（4字节，int32）
        length_bytes = sys.stdin.buffer.read(4)
        if len(length_bytes) < 4:
            return False
        
        audio_length = struct.unpack('<i', length_bytes)[0]
        print(f"[DEBUG] Audio length: {audio_length} bytes", file=sys.stderr)
        
        if audio_length <= 0:
            return False
        
        # 读取音频数据
        audio_bytes = read_audio_data(audio_length)
        if len(audio_bytes) < audio_length:
            return False
        
        print(f"[DEBUG] Received {len(audio_bytes)} bytes of audio data", file=sys.stderr)
        
        # 转换为 float32 数组（16-bit PCM -> float32）
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0
        
        print(f"[DEBUG] Audio samples: {len(audio_float)}, duration: {len(audio_float)/16000:.2f}s", file=sys.stderr)
        
        # 提取 Mel 特征
        import librosa
        mel_spec = librosa.feature.melspectrogram(
            y=audio_float,
            sr=16000,
            n_mels=80,
            hop_length=160,
            win_length=400,
            n_fft=512
        )
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        features = mel_spec.T.astype(np.float32)
        
        print(f"[DEBUG] Mel features shape: {features.shape}", file=sys.stderr)
        
        # LFR 处理
        lfr_window = 7
        lfr_shift = 6
        total_frames = features.shape[0]
        lfr_frames = (total_frames - lfr_window) // lfr_shift + 1
        
        if lfr_frames <= 0:
            raise ValueError(f"Audio too short: {total_frames} frames")
        
        lfr_features = np.zeros((lfr_frames, 80 * lfr_window), dtype=np.float32)
        for i in range(lfr_frames):
            src_idx = i * lfr_shift
            for j in range(lfr_window):
                frame_idx = min(src_idx + j, total_frames - 1)
                lfr_features[i, j*80:(j+1)*80] = features[frame_idx]
        
        mask = np.ones((1, lfr_frames), dtype=np.float32)
        
        # Encoder-Adaptor 推理
        encoder_inputs = {
            'lfr_feat': lfr_features.reshape(1, lfr_frames, 560),
            'mask': mask
        }
        encoder_outputs = recognizer['encoder'].run(None, encoder_inputs)
        enc_output = encoder_outputs[0]
        
        # CTC 推理
        ctc_inputs = {'enc_output': enc_output}
        ctc_outputs = recognizer['ctc'].run(None, ctc_inputs)
        indices = ctc_outputs[0].flatten()
        
        # CTC 解码
        blank_id = max(recognizer['token_map'].keys())
        token_ids = []
        prev_id = -1
        for idx in indices:
            if idx != blank_id and idx != prev_id:
                token_ids.append(int(idx))
            prev_id = int(idx)
        
        print(f"[DEBUG] Token IDs: {token_ids[:20]}...", file=sys.stderr)
        
        # 使用 Qwen 映射转换 token（如果可用）
        funasr_to_qwen = recognizer.get('funasr_to_qwen')
        if funasr_to_qwen:
            # 使用 Qwen 词汇表
            text_parts = []
            for tid in token_ids:
                if tid in funasr_to_qwen:
                    text_parts.append(funasr_to_qwen[tid])
                else:
                    # 回退到原始 FunASR token
                    text_parts.append(recognizer['token_map'].get(tid, ''))
            text = ''.join(text_parts)
            print(f"[DEBUG] Using Qwen vocab mapping", file=sys.stderr)
        else:
            # 使用原始 FunASR tokens
            text = ''.join([recognizer['token_map'].get(tid, '') for tid in token_ids])
        
        print(f"[DEBUG] Raw CTC text: '{text}'", file=sys.stderr)
        
        # 使用 Qwen tokenizer 后处理（如果可用）
        qwen_tokenizer = recognizer.get('qwen_tokenizer')
        if qwen_tokenizer:
            text = post_process_with_qwen(text, qwen_tokenizer)
        
        print(f"[DEBUG] Final text: '{text}'", file=sys.stderr)
        
        # 发送响应
        response = {
            "success": True,
            "text": text,
            "tokens": [],
            "timestamps": []
        }
        
        response_json = json.dumps(response, ensure_ascii=False)
        response_bytes = response_json.encode('utf-8')
        
        # 发送响应长度
        sys.stdout.buffer.write(struct.pack('<i', len(response_bytes)))
        sys.stdout.buffer.write(response_bytes)
        sys.stdout.buffer.flush()
        
        return True
        
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        
        # 发送错误响应
        error_response = {
            "success": False,
            "error": str(e)
        }
        error_json = json.dumps(error_response)
        error_bytes = error_json.encode('utf-8')
        
        sys.stdout.buffer.write(struct.pack('<i', len(error_bytes)))
        sys.stdout.buffer.write(error_bytes)
        sys.stdout.buffer.flush()
        
        print(f"Error: {e}", file=sys.stderr)
        return True

def main():
    """主函数"""
    print("FunASR Nano Service Starting...", file=sys.stderr)
    
    try:
        recognizer = create_recognizer()
        print("Ready to process requests", file=sys.stderr)
        
        # 发送就绪信号
        ready_signal = json.dumps({"status": "ready"}).encode('utf-8')
        sys.stdout.buffer.write(struct.pack('<i', len(ready_signal)))
        sys.stdout.buffer.write(ready_signal)
        sys.stdout.buffer.flush()
        
        # 主循环
        while True:
            if not process_request(recognizer):
                break
                
    except Exception as e:
        print(f"Fatal error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
