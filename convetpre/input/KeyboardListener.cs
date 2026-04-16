using System.Runtime.InteropServices;

namespace deplayer.developer.convetpre.Input;

/// <summary>
/// 键盘监听器，用于检测 F9 键的按下和释放
/// 使用 X11 全局键盘钩子，支持后台监听
/// </summary>
public class KeyboardListener : IDisposable
{
    private bool _isListening;
    private Thread? _listenThread;
    
    public event Action<KeyEventArgs>? KeyDown;
    public event Action<KeyEventArgs>? KeyUp;

    // X11 相关常量
    private const int KeyPress = 2;
    private const int KeyRelease = 3;
    private const int F9KeyCode = 75; // X11 keycode for F9

    [DllImport("libX11.so.6")]
    private static extern IntPtr XOpenDisplay(string display);

    [DllImport("libX11.so.6")]
    private static extern int XCloseDisplay(IntPtr display);

    [DllImport("libX11.so.6")]
    private static extern IntPtr XRootWindow(IntPtr display, int screen_number);

    [DllImport("libX11.so.6")]
    private static extern int XSelectInput(IntPtr display, IntPtr window, long event_mask);

    [DllImport("libX11.so.6")]
    private static extern int XNextEvent(IntPtr display, IntPtr event_return);

    [DllImport("libX11.so.6")]
    private static extern int XQueryKeymap(IntPtr display, byte[] keys_return);

    [StructLayout(LayoutKind.Sequential)]
    private struct XEvent
    {
        public int type;
        // 简化版，只需要 type 字段
    }

    /// <summary>
    /// 开始监听键盘事件
    /// </summary>
    public void StartListening()
    {
        if (_isListening)
        {
            Console.WriteLine("已经在监听键盘...");
            return;
        }

        _isListening = true;
        _listenThread = new Thread(ListenKeyboardEvents)
        {
            IsBackground = true,
            Name = "KeyboardListener"
        };
        _listenThread.Start();
        
        Console.WriteLine("⌨ 键盘监听已启动（X11 模式）");
        Console.WriteLine("提示: 可以在任何窗口中按 F9，无需焦点");
    }

    /// <summary>
    /// 停止监听
    /// </summary>
    public void StopListening()
    {
        _isListening = false;
        _listenThread?.Join(1000);
        Console.WriteLine("⌨ 键盘监听已停止");
    }

    /// <summary>
    /// 监听键盘事件（X11 实现）
    /// </summary>
    private void ListenKeyboardEvents()
    {
        IntPtr display = IntPtr.Zero;
        
        try
        {
            // 打开 X11 显示
            display = XOpenDisplay(string.Empty);
            if (display == IntPtr.Zero)
            {
                Console.WriteLine("✗ 无法连接到 X11 显示服务器");
                Console.WriteLine("提示: 请确保在图形界面环境中运行");
                return;
            }

            Console.WriteLine("✓ 已连接到 X11 显示服务器");

            // 轮询键盘状态
            var keyMap = new byte[32];
            bool f9WasPressed = false;

            while (_isListening)
            {
                // 查询键盘状态
                XQueryKeymap(display, keyMap);

                // 检查 F9 键状态 (keycode 75)
                int byteIndex = F9KeyCode / 8;
                int bitIndex = F9KeyCode % 8;
                bool f9IsPressed = (keyMap[byteIndex] & (1 << bitIndex)) != 0;

                // 检测按下事件
                if (f9IsPressed && !f9WasPressed)
                {
                    f9WasPressed = true;
                    var keyArgs = new KeyEventArgs
                    {
                        KeyCode = Keys.F9,
                        IsPressed = true,
                        IsReleased = false
                    };
                    KeyDown?.Invoke(keyArgs);
                }
                // 检测释放事件
                else if (!f9IsPressed && f9WasPressed)
                {
                    f9WasPressed = false;
                    var keyArgs = new KeyEventArgs
                    {
                        KeyCode = Keys.F9,
                        IsPressed = false,
                        IsReleased = true
                    };
                    KeyUp?.Invoke(keyArgs);
                }

                // 短暂休眠
                Thread.Sleep(20);
            }
        }
        catch (DllNotFoundException ex)
        {
            Console.WriteLine($"✗ 未找到 X11 库: {ex.Message}");
            Console.WriteLine("提示: 请安装 libx11 (sudo apt-get install libx11-dev)");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 键盘监听错误: {ex.Message}");
        }
        finally
        {
            if (display != IntPtr.Zero)
            {
                XCloseDisplay(display);
            }
        }
    }

    public void Dispose()
    {
        StopListening();
    }
}

/// <summary>
/// 按键事件参数
/// </summary>
public class KeyEventArgs : EventArgs
{
    public Keys KeyCode { get; set; }
    public bool IsPressed { get; set; }
    public bool IsReleased { get; set; }
}

/// <summary>
/// 按键枚举（使用 .NET 内置的 ConsoleKey）
/// </summary>
public enum Keys
{
    F9 = ConsoleKey.F9
}
