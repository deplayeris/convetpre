using deplayer.developer.convetpre.Funasr;
using deplayer.developer.convetpre.Audio;
using deplayer.developer.convetpre.Inference;
using deplayer.developer.convetpre.Input;

namespace deplayer.developer.convetpre;

public class MainClass
{
    private static AudioRecorder? _audioRecorder;
    private static PythonFunasrClient? _pythonClient;
    private static KeyboardListener? _keyboardListener;
    private static TextSimulator? _textSimulator;
    
    public static async Task Main(string[] args)
    {
        Console.WriteLine("Convetpre PCVT");
        Console.WriteLine("0.1d.1");
        Console.WriteLine("在长按F9时说话，松开则输入文本");
        Console.WriteLine();
        
        try
        {
            await InitializeAsync();
            Run();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\n✗ 程序错误: {ex.Message}");
            Console.WriteLine($"详细信息: {ex.StackTrace}");
        }
        finally
        {
            Cleanup();
        }
    }
    
    /// <summary>
    /// 初始化所有组件
    /// </summary>
    private static async Task InitializeAsync()
    {
        Console.WriteLine("=== 初始化 Convetpre ===\n");
        
        // 1. 创建音频录制器
        _audioRecorder = new AudioRecorder
        {
            SampleRate = 16000,
            Channels = 1
        };
        
        // 2. 初始化 Python FunASR 服务
        _pythonClient = new PythonFunasrClient();
        var initialized = await _pythonClient.InitializeAsync();
        
        if (!initialized)
        {
            Console.WriteLine("\n✗ Python 服务初始化失败");
            Console.WriteLine("请确保已安装依赖: pip install onnxruntime numpy librosa");
            Environment.Exit(1);
        }
        
        // 3. 创建文本模拟器
        _textSimulator = new TextSimulator();
        
        // 4. 设置键盘监听
        _keyboardListener = new KeyboardListener();
        _keyboardListener.KeyDown += OnKeyDown;
        _keyboardListener.KeyUp += OnKeyUp;
        
        Console.WriteLine("\n✓ 初始化完成！\n");
    }
    
    /// <summary>
    /// 运行主循环
    /// </summary>
    private static void Run()
    {
        Console.WriteLine("=== 开始语音输入 ===");
        Console.WriteLine("提示: 可以在任何窗口中长按 F9 录音，松开停止");
        Console.WriteLine("按 Ctrl+C 退出程序\n");
        
        // 启动键盘监听
        _keyboardListener?.StartListening();
        
        // 保持程序运行
        var exitEvent = new ManualResetEvent(false);
        Console.CancelKeyPress += (sender, e) =>
        {
            e.Cancel = true;
            exitEvent.Set();
        };
        
        exitEvent.WaitOne();
    }
    
    /// <summary>
    /// F9 键按下事件
    /// </summary>
    private static void OnKeyDown(KeyEventArgs e)
    {
        try
        {
            _audioRecorder?.StartRecording();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 开始录音失败: {ex.Message}");
        }
    }
    
    /// <summary>
    /// F9 键释放事件
    /// </summary>
    private static async void OnKeyUp(KeyEventArgs e)
    {
        try
        {
            // 停止录音
            var audioData = _audioRecorder?.StopRecording();
            
            if (audioData != null && audioData.Length > 0)
            {
                // 可选：保存录音用于调试
                // _audioRecorder?.SaveToWav($"debug_{DateTime.Now:yyyyMMdd_HHmmss}.wav");
                
                // 通过 Python 服务识别语音
                var recognizedText = await _pythonClient!.RecognizeAsync(audioData);
                
                if (!string.IsNullOrEmpty(recognizedText))
                {
                    // 模拟输入文本
                    _textSimulator?.TypeText(recognizedText);
                }
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 处理录音失败: {ex.Message}");
            Console.WriteLine($"详细信息: {ex.StackTrace}");
        }
    }
    
    /// <summary>
    /// 清理资源
    /// </summary>
    private static void Cleanup()
    {
        Console.WriteLine("\n正在清理资源...");
        
        _keyboardListener?.Dispose();
        _audioRecorder?.Dispose();
        _pythonClient?.Dispose();
        
        Console.WriteLine("✓ 资源已清理");
    }
}