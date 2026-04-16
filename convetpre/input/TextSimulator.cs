using System.Runtime.InteropServices;

namespace deplayer.developer.convetpre.Input;

/// <summary>
/// 文本输入模拟器，模拟键盘输入文本
/// </summary>
public class TextSimulator
{
    /// <summary>
    /// 模拟输入文本（使用剪贴板 + Ctrl+V）
    /// </summary>
    public void TypeText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return;

        try
        {
            // 方法 1: 使用剪贴板粘贴（最可靠，不会触发输入法）
            TryClipboardPaste(text);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 剪贴板输入失败: {ex.Message}");
            
            // 备选方案：尝试 xdotool type（可能触发输入法）
            try
            {
                var escapedText = EscapeShellArgument(text);
                ExecuteCommand($"xdotool type --delay 10 --clearmodifiers '{escapedText}'");
                Console.WriteLine($"✓ 已输入文本: {text}");
            }
            catch (Exception ex2)
            {
                Console.WriteLine($"✗ 所有输入方法都失败: {ex2.Message}");
            }
        }
    }

    /// <summary>
    /// 使用剪贴板粘贴文本
    /// </summary>
    private void TryClipboardPaste(string text)
    {
        // 设置剪贴板内容
        ExecuteCommand($"echo -n '{EscapeShellArgument(text)}' | xclip -selection clipboard");
        
        // 短暂延迟，确保剪贴板设置成功
        System.Threading.Thread.Sleep(50);
        
        // 模拟 Ctrl+V 粘贴
        ExecuteCommand("xdotool key ctrl+v");
        
        Console.WriteLine($"✓ 已输入文本: {text}");
    }

    /// <summary>
    /// 执行 shell 命令
    /// </summary>
    private void ExecuteCommand(string command)
    {
        using var process = new System.Diagnostics.Process();
        process.StartInfo.FileName = "/bin/bash";
        process.StartInfo.Arguments = $"-c \"{command}\"";
        process.StartInfo.UseShellExecute = false;
        process.StartInfo.RedirectStandardOutput = true;
        process.StartInfo.RedirectStandardError = true;
        process.Start();
        
        process.WaitForExit(5000); // 最多等待 5 秒
        
        if (process.ExitCode != 0)
        {
            var error = process.StandardError.ReadToEnd();
            if (!string.IsNullOrEmpty(error))
            {
                throw new Exception($"命令执行失败: {error}");
            }
        }
    }

    /// <summary>
    /// 转义 shell 参数
    /// </summary>
    private string EscapeShellArgument(string argument)
    {
        // 转义单引号
        return argument.Replace("'", "'\\''");
    }
}
