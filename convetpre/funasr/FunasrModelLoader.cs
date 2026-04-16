using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace deplayer.developer.convetpre.Funasr;

/// <summary>
/// FunASR 模型加载器，负责加载 ONNX 模型和词汇表
/// </summary>
public class FunasrModelLoader : IDisposable
{
    private readonly string _modelDirectory;
    private InferenceSession? _ctcSession;
    private InferenceSession? _encoderAdaptorSession;
    private Dictionary<int, string> _tokenMap = new();
    
    public bool IsLoaded { get; private set; }

    public FunasrModelLoader(string modelDirectory)
    {
        _modelDirectory = modelDirectory;
    }

    /// <summary>
    /// 加载所有模型和词汇表
    /// </summary>
    public void LoadModels()
    {
        Console.WriteLine("正在加载 FunASR 模型...");
        
        try
        {
            // 加载 CTC 模型
            var ctcPath = Path.Combine(_modelDirectory, "Fun-ASR-Nano-CTC.int4.onnx");
            if (File.Exists(ctcPath))
            {
                _ctcSession = new InferenceSession(ctcPath);
                Console.WriteLine($"✓ CTC 模型加载成功: {ctcPath}");
            }
            else
            {
                throw new FileNotFoundException($"CTC 模型文件不存在: {ctcPath}");
            }

            // 加载 Encoder-Adaptor 模型
            var encoderPath = Path.Combine(_modelDirectory, "Fun-ASR-Nano-Encoder-Adaptor.int4.onnx");
            if (File.Exists(encoderPath))
            {
                _encoderAdaptorSession = new InferenceSession(encoderPath);
                Console.WriteLine($"✓ Encoder-Adaptor 模型加载成功: {encoderPath}");
            }
            else
            {
                throw new FileNotFoundException($"Encoder-Adaptor 模型文件不存在: {encoderPath}");
            }

            // 加载词汇表
            LoadTokens();
            
            IsLoaded = true;
            Console.WriteLine("✓ 所有模型加载完成！\n");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 模型加载失败: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// 加载 tokens.txt 词汇表
    /// </summary>
    private void LoadTokens()
    {
        var tokensPath = Path.Combine(_modelDirectory, "tokens.txt");
        if (!File.Exists(tokensPath))
        {
            throw new FileNotFoundException($"词汇表文件不存在: {tokensPath}");
        }

        var lines = File.ReadAllLines(tokensPath);
        foreach (var line in lines)
        {
            var parts = line.Trim().Split(new[] { ' ', '\t' }, 2);
            if (parts.Length == 2 && int.TryParse(parts[1], out int index))
            {
                var tokenText = parts[0];
                
                // 尝试 base64 解码（FunASR tokens 通常是 base64 编码的）
                try
                {
                    var decodedBytes = Convert.FromBase64String(tokenText);
                    tokenText = System.Text.Encoding.UTF8.GetString(decodedBytes);
                }
                catch
                {
                    // 如果不是 base64，保持原样
                }
                
                _tokenMap[index] = tokenText;
            }
        }

        Console.WriteLine($"✓ 词汇表加载成功，共 {_tokenMap.Count} 个 token");
        
        // 打印一些样例 token
        if (_tokenMap.Count > 0)
        {
            var sampleIds = new[] { 0, 1, 2, _tokenMap.Keys.Max() - 1, _tokenMap.Keys.Max() };
            Console.WriteLine("Token 样例:");
            foreach (var id in sampleIds)
            {
                if (_tokenMap.TryGetValue(id, out var token))
                {
                    Console.WriteLine($"  ID {id}: '{token}'");
                }
            }
        }
    }

    /// <summary>
    /// 获取 CTC 推理会话
    /// </summary>
    public InferenceSession GetCtcSession()
    {
        if (_ctcSession == null || !IsLoaded)
            throw new InvalidOperationException("模型未加载");
        return _ctcSession;
    }

    /// <summary>
    /// 获取 Encoder-Adaptor 推理会话
    /// </summary>
    public InferenceSession GetEncoderAdaptorSession()
    {
        if (_encoderAdaptorSession == null || !IsLoaded)
            throw new InvalidOperationException("模型未加载");
        return _encoderAdaptorSession;
    }

    /// <summary>
    /// 将 token ID 转换为文本
    /// </summary>
    public string DecodeTokens(List<int> tokenIds)
    {
        if (tokenIds == null || tokenIds.Count == 0)
            return string.Empty;
            
        // Blank token 是最大的 ID
        int blankId = _tokenMap.Keys.Max();
        
        var result = new System.Text.StringBuilder();
        foreach (var tokenId in tokenIds)
        {
            // 跳过 blank token
            if (tokenId == blankId)
                continue;
                
            if (_tokenMap.TryGetValue(tokenId, out var token))
            {
                // 跳过其他特殊 token
                if (token == "<blank>" || token == "<unk>" || token == "<sos/eos>" || token == "<blk>")
                    continue;
                
                result.Append(token);
            }
        }
        return result.ToString();
    }

    /// <summary>
    /// 获取输入元数据信息
    /// </summary>
    public void PrintModelInfo()
    {
        if (_ctcSession != null)
        {
            Console.WriteLine("\n=== CTC 模型信息 ===");
            foreach (var input in _ctcSession.InputMetadata)
            {
                Console.WriteLine($"输入: {input.Key}, 类型: {input.Value.ElementType}, 维度: [{string.Join(", ", input.Value.Dimensions)}]");
            }
            foreach (var output in _ctcSession.OutputMetadata)
            {
                Console.WriteLine($"输出: {output.Key}, 类型: {output.Value.ElementType}, 维度: [{string.Join(", ", output.Value.Dimensions)}]");
            }
        }

        if (_encoderAdaptorSession != null)
        {
            Console.WriteLine("\n=== Encoder-Adaptor 模型信息 ===");
            foreach (var input in _encoderAdaptorSession.InputMetadata)
            {
                Console.WriteLine($"输入: {input.Key}, 类型: {input.Value.ElementType}, 维度: [{string.Join(", ", input.Value.Dimensions)}]");
            }
            foreach (var output in _encoderAdaptorSession.OutputMetadata)
            {
                Console.WriteLine($"输出: {output.Key}, 类型: {output.Value.ElementType}, 维度: [{string.Join(", ", output.Value.Dimensions)}]");
            }
        }
    }

    public void Dispose()
    {
        _ctcSession?.Dispose();
        _encoderAdaptorSession?.Dispose();
    }
}
