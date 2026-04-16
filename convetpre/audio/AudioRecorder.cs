using System.Runtime.InteropServices;

namespace deplayer.developer.convetpre.Audio;

/// <summary>
/// 音频录制器，支持实时录音和保存
/// 使用 ALSA/PulseAudio 进行 Linux 原生录音
/// </summary>
public class AudioRecorder : IDisposable
{
    private System.Diagnostics.Process? _arecordProcess;
    private MemoryStream? _audioStream;
    private bool _isRecording;
    
    public bool IsRecording => _isRecording;
    
    /// <summary>
    /// 录音采样率（FunASR 通常需要 16000Hz）
    /// </summary>
    public int SampleRate { get; set; } = 16000;
    
    /// <summary>
    /// 录音通道数（单声道）
    /// </summary>
    public int Channels { get; set; } = 1;
    
    /// <summary>
    /// 位深度（16位）
    /// </summary>
    public int BitsPerSample { get; set; } = 16;

    /// <summary>
    /// 开始录音
    /// </summary>
    public void StartRecording()
    {
        if (_isRecording)
        {
            Console.WriteLine("已经在录音中...");
            return;
        }

        try
        {
            _audioStream = new MemoryStream();
            
            // 使用 arecord 命令进行录音（Linux ALSA）
            var startInfo = new System.Diagnostics.ProcessStartInfo
            {
                FileName = "arecord",
                Arguments = $"-f S16_LE -r {SampleRate} -c {Channels} -t raw",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            
            Console.WriteLine($"[DEBUG] Starting arecord with args: {startInfo.Arguments}");
            _arecordProcess = System.Diagnostics.Process.Start(startInfo);
            
            if (_arecordProcess == null)
            {
                throw new Exception("无法启动 arecord 进程");
            }
            
            // 异步读取 stderr（错误信息）
            Task.Run(() => ReadStderr());
            
            // 异步读取音频数据
            Task.Run(() => ReadAudioData());
            
            _isRecording = true;
            Console.WriteLine("🎤 开始录音... (松开 F9 停止)");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 录音启动失败: {ex.Message}");
            Console.WriteLine("提示: 请确保已安装 alsa-utils (sudo apt-get install alsa-utils)");
            throw;
        }
    }

    /// <summary>
    /// 异步读取音频数据
    /// </summary>
    private async Task ReadAudioData()
    {
        if (_arecordProcess == null || _audioStream == null) return;
        
        var buffer = new byte[4096];
        int totalBytes = 0;
        try
        {
            while (_isRecording && !_arecordProcess.HasExited)
            {
                int bytesRead = await _arecordProcess.StandardOutput.BaseStream.ReadAsync(buffer, 0, buffer.Length);
                if (bytesRead > 0)
                {
                    await _audioStream.WriteAsync(buffer, 0, bytesRead);
                    totalBytes += bytesRead;
                }
            }
            Console.WriteLine($"[DEBUG] Total audio bytes recorded: {totalBytes}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"读取音频数据错误: {ex.Message}");
        }
    }

    /// <summary>
    /// 异步读取 arecord 的错误输出
    /// </summary>
    private async Task ReadStderr()
    {
        if (_arecordProcess == null) return;
        
        try
        {
            using var reader = _arecordProcess.StandardError;
            string? line;
            
            while ((line = await reader.ReadLineAsync()) != null)
            {
                Console.WriteLine($"[arecord] {line}");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Stderr 读取错误: {ex.Message}");
        }
    }

    /// <summary>
    /// 停止录音并返回音频数据（16-bit PCM 字节数组）
    /// </summary>
    public byte[] StopRecording()
    {
        if (!_isRecording)
        {
            Console.WriteLine("当前没有在录音");
            return Array.Empty<byte>();
        }

        _isRecording = false;
        
        try
        {
            // 终止 arecord 进程
            _arecordProcess?.Kill();
            _arecordProcess?.WaitForExit(1000);
            _arecordProcess?.Dispose();
            _arecordProcess = null;
            
            Console.WriteLine("⏹ 录音停止，正在处理...");
            
            // 返回原始字节数据（16-bit PCM）
            if (_audioStream != null)
            {
                var audioData = _audioStream.ToArray();
                _audioStream.Dispose();
                _audioStream = null;
                
                return audioData;
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"停止录音错误: {ex.Message}");
        }
        
        return Array.Empty<byte>();
    }

    /// <summary>
    /// 获取录制的原始字节数据
    /// </summary>
    public byte[] GetRawAudioData()
    {
        return _audioStream?.ToArray() ?? Array.Empty<byte>();
    }

    /// <summary>
    /// 将字节数组转换为归一化的浮点数组
    /// </summary>
    private float[] ConvertToFloatArray(byte[] data)
    {
        // 16位 PCM 数据，每两个字节一个采样点
        int sampleCount = data.Length / 2;
        float[] samples = new float[sampleCount];
        
        for (int i = 0; i < sampleCount; i++)
        {
            short sample = BitConverter.ToInt16(data, i * 2);
            samples[i] = sample / 32768f; // 归一化到 -1.0 到 1.0
        }
        
        return samples;
    }

    /// <summary>
    /// 保存录音到 WAV 文件（用于调试）
    /// </summary>
    public void SaveToWav(string filePath)
    {
        var audioData = GetRawAudioData();
        if (audioData.Length == 0)
        {
            Console.WriteLine("没有音频数据可保存");
            return;
        }

        try
        {
            // 创建简单的 WAV 文件头
            using var writer = new BinaryWriter(File.OpenWrite(filePath));
            
            // RIFF header
            writer.Write(System.Text.Encoding.ASCII.GetBytes("RIFF"));
            writer.Write(36 + audioData.Length); // File size - 8
            writer.Write(System.Text.Encoding.ASCII.GetBytes("WAVE"));
            
            // fmt chunk
            writer.Write(System.Text.Encoding.ASCII.GetBytes("fmt "));
            writer.Write(16); // Subchunk1Size
            writer.Write((short)1); // AudioFormat (PCM)
            writer.Write((short)Channels);
            writer.Write(SampleRate);
            writer.Write(SampleRate * Channels * BitsPerSample / 8); // ByteRate
            writer.Write((short)(Channels * BitsPerSample / 8)); // BlockAlign
            writer.Write((short)BitsPerSample);
            
            // data chunk
            writer.Write(System.Text.Encoding.ASCII.GetBytes("data"));
            writer.Write(audioData.Length);
            writer.Write(audioData);
            
            Console.WriteLine($"✓ 音频已保存到: {filePath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 保存音频失败: {ex.Message}");
        }
    }

    public void Dispose()
    {
        if (_isRecording)
        {
            StopRecording();
        }
        
        _arecordProcess?.Dispose();
        _audioStream?.Dispose();
    }
}
