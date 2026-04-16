using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace deplayer.developer.convetpre.Inference;

/// <summary>
/// Python FunASR 服务客户端
/// 通过 stdin/stdout 与 Python 进程通信
/// </summary>
public class PythonFunasrClient : IDisposable
{
    private Process? _pythonProcess;
    private bool _isInitialized;
    private readonly string _scriptPath;

    public PythonFunasrClient(string? scriptPath = null)
    {
        _scriptPath = scriptPath ?? Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "funasr_service.py");
        if (!File.Exists(_scriptPath))
        {
            // 尝试从源代码目录查找
            _scriptPath = Path.Combine(Directory.GetCurrentDirectory(), "funasr_service.py");
        }
    }

    /// <summary>
    /// 初始化 Python 服务
    /// </summary>
    public async Task<bool> InitializeAsync()
    {
        if (_isInitialized)
            return true;

        if (!File.Exists(_scriptPath))
        {
            Console.WriteLine($"✗ Python 脚本不存在: {_scriptPath}");
            return false;
        }

        try
        {
            Console.WriteLine("正在启动 Python FunASR 服务...");
            
            var startInfo = new ProcessStartInfo
            {
                FileName = "python3",
                Arguments = $"\"{_scriptPath}\"",
                UseShellExecute = false,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            _pythonProcess = Process.Start(startInfo);
            
            if (_pythonProcess == null)
            {
                Console.WriteLine("✗ 无法启动 Python 进程");
                return false;
            }

            // 异步读取 stderr（日志）
            _ = Task.Run(() => ReadStderr());

            // 等待就绪信号
            var readySignal = await ReadResponseAsync();
            if (readySignal != null)
            {
                var root = readySignal.RootElement;
                if (root.TryGetProperty("status", out var statusProp) && 
                    statusProp.GetString() == "ready")
                {
                    _isInitialized = true;
                    Console.WriteLine("✓ Python FunASR 服务已就绪");
                    return true;
                }
            }
            
            Console.WriteLine("✗ Python 服务未正确初始化");
            return false;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 初始化失败: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// 识别音频数据
    /// </summary>
    /// <param name="audioData">16-bit PCM 音频数据</param>
    /// <returns>识别结果文本</returns>
    public async Task<string> RecognizeAsync(byte[] audioData)
    {
        if (!_isInitialized || _pythonProcess == null)
        {
            Console.WriteLine("⚠ Python 服务未初始化");
            return string.Empty;
        }

        try
        {
            // 发送音频数据长度
            var lengthBytes = BitConverter.GetBytes(audioData.Length);
            await _pythonProcess.StandardInput.BaseStream.WriteAsync(lengthBytes, 0, 4);
            
            // 发送音频数据
            await _pythonProcess.StandardInput.BaseStream.WriteAsync(audioData, 0, audioData.Length);
            await _pythonProcess.StandardInput.BaseStream.FlushAsync();

            // 读取响应
            var response = await ReadResponseAsync();
            
            if (response != null)
            {
                var root = response.RootElement;
                
                if (root.TryGetProperty("success", out var successProp) && 
                    successProp.GetBoolean())
                {
                    var text = root.GetProperty("text").GetString() ?? string.Empty;
                    return text;
                }
                else
                {
                    var error = root.TryGetProperty("error", out var errorProp) 
                        ? errorProp.GetString() ?? "未知错误" 
                        : "未知错误";
                    Console.WriteLine($"✗ 识别失败: {error}");
                    return string.Empty;
                }
            }
            
            Console.WriteLine("✗ 未收到响应");
            return string.Empty;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 识别异常: {ex.Message}");
            return string.Empty;
        }
    }

    /// <summary>
    /// 读取 JSON 响应
    /// </summary>
    private async Task<JsonDocument?> ReadResponseAsync()
    {
        if (_pythonProcess == null)
            return null;

        // 读取响应长度（4字节）
        var lengthBuffer = new byte[4];
        int bytesRead = await _pythonProcess.StandardOutput.BaseStream.ReadAsync(lengthBuffer, 0, 4);
        
        if (bytesRead < 4)
            return null;

        int responseLength = BitConverter.ToInt32(lengthBuffer, 0);
        
        if (responseLength <= 0 || responseLength > 10 * 1024 * 1024) // 最大 10MB
            return null;

        // 读取响应数据
        var responseBuffer = new byte[responseLength];
        int totalRead = 0;
        while (totalRead < responseLength)
        {
            int read = await _pythonProcess.StandardOutput.BaseStream.ReadAsync(
                responseBuffer, totalRead, responseLength - totalRead);
            
            if (read == 0)
                break;
                
            totalRead += read;
        }

        if (totalRead < responseLength)
            return null;

        // 解析 JSON
        var jsonString = Encoding.UTF8.GetString(responseBuffer);
        return JsonDocument.Parse(jsonString);
    }

    /// <summary>
    /// 异步读取 stderr 日志
    /// </summary>
    private async Task ReadStderr()
    {
        if (_pythonProcess == null)
            return;

        try
        {
            using var reader = _pythonProcess.StandardError;
            string? line;
            
            while ((line = await reader.ReadLineAsync()) != null)
            {
                Console.WriteLine($"[Python] {line}");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Stderr 读取错误: {ex.Message}");
        }
    }

    public void Dispose()
    {
        if (_pythonProcess != null && !_pythonProcess.HasExited)
        {
            try
            {
                _pythonProcess.Kill();
                _pythonProcess.WaitForExit(1000);
            }
            catch { }
            
            _pythonProcess.Dispose();
        }
    }
}
