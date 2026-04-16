using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using deplayer.developer.convetpre.Funasr;

namespace deplayer.developer.convetpre.Inference;

/// <summary>
/// FunASR 推理引擎，执行语音识别
/// </summary>
public class SpeechRecognitionEngine : IDisposable
{
    private readonly FunasrModelLoader _modelLoader;
    private readonly Audio.AudioPreprocessor _preprocessor;

    public SpeechRecognitionEngine(FunasrModelLoader modelLoader)
    {
        _modelLoader = modelLoader;
        _preprocessor = new Audio.AudioPreprocessor(sampleRate: 16000);
    }

    /// <summary>
    /// 识别音频并返回文本
    /// </summary>
    public string Recognize(float[] audioData)
    {
        if (!_modelLoader.IsLoaded)
        {
            throw new InvalidOperationException("模型未加载");
        }

        if (audioData == null || audioData.Length == 0)
        {
            Console.WriteLine("⚠ 音频数据为空");
            return string.Empty;
        }

        try
        {
            Console.WriteLine($"🔄 开始识别，音频长度: {audioData.Length} 采样点 ({audioData.Length / 16000.0:F2} 秒)");

            // 1. 预处理音频
            var features = _preprocessor.ProcessAudio(audioData);
            int numFrames = features.Length / 80;
            Console.WriteLine($"✓ 特征提取完成: {numFrames} 帧 x 80 维 = {features.Length} 元素");

            // 2. 使用 Encoder-Adaptor 模型处理（包含 LFR）
            var encoderOutput = RunEncoderAdaptor(features);
            Console.WriteLine($"✓ Encoder-Adaptor 推理完成，输出维度: {encoderOutput.Length}");

            // 3. 使用 CTC 模型解码
            var tokenIds = RunCtcDecoder(encoderOutput);
            Console.WriteLine($"✓ CTC 解码完成，获得 {tokenIds.Count} 个 tokens");

            // 4. 转换为文本
            var text = _modelLoader.DecodeTokens(tokenIds);
            Console.WriteLine($"✓ 识别结果: {text}");

            return text;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"✗ 识别失败: {ex.Message}");
            Console.WriteLine($"详细信息: {ex.StackTrace}");
            return string.Empty;
        }
    }

    /// <summary>
    /// 运行 Encoder-Adaptor 模型
    /// </summary>
    private float[] RunEncoderAdaptor(float[] features)
    {
        var session = _modelLoader.GetEncoderAdaptorSession();
        
        // FunASR 使用 LFR (Low Frame Rate) 特征
        // 需要将 7 帧 80 维特征拼接成 1 帧 560 维特征
        int featureDim = 80; // Mel 滤波器数量
        int totalFrames = features.Length / featureDim;
        
        // LFR 配置: window_size=7, shift=6
        int lfrWindowSize = 7;
        int lfrShift = 6;
        int lfrFeatureDim = featureDim * lfrWindowSize; // 80 * 7 = 560
        
        // 计算 LFR 后的帧数
        int lfrFrames = (totalFrames - lfrWindowSize) / lfrShift + 1;
        if (lfrFrames <= 0)
        {
            throw new InvalidOperationException($"音频太短，无法提取 LFR 特征。需要至少 {lfrWindowSize} 帧");
        }
        
        // 构建 LFR 特征
        var lfrFeatures = new float[lfrFrames * lfrFeatureDim];
        
        for (int i = 0; i < lfrFrames; i++)
        {
            int srcFrameIndex = i * lfrShift;
            for (int j = 0; j < lfrWindowSize; j++)
            {
                int frameIdx = Math.Min(srcFrameIndex + j, totalFrames - 1); // 边界处理
                for (int k = 0; k < featureDim; k++)
                {
                    lfrFeatures[i * lfrFeatureDim + j * featureDim + k] = 
                        features[frameIdx * featureDim + k];
                }
            }
        }
        
        Console.WriteLine($"LFR 特征: {lfrFrames} 帧 x {lfrFeatureDim} 维");
        
        // 创建输入张量 [batch, time, feature_dim]
        var inputTensor = new DenseTensor<float>(lfrFeatures, new[] { 1, lfrFrames, lfrFeatureDim });
        
        // 创建 mask (全 1 表示有效)
        var maskData = new float[lfrFrames];
        Array.Fill(maskData, 1.0f);
        var maskTensor = new DenseTensor<float>(maskData, new[] { 1, lfrFrames });
        
        // 获取输入名称
        var inputNames = session.InputMetadata.Keys.ToArray();
        Console.WriteLine($"Encoder 输入名称: [{string.Join(", ", inputNames)}]");
        
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputNames[0], inputTensor), // lfr_feat
            NamedOnnxValue.CreateFromTensor(inputNames[1], maskTensor)   // mask
        };

        using var results = session.Run(inputs);
        
        // 打印所有输出信息
        Console.WriteLine($"Encoder 输出数量: {results.Count()}");
        foreach (var result in results)
        {
            var tensor = result.AsTensor<float>();
            var dims = string.Join(", ", tensor.Dimensions.ToArray());
            Console.WriteLine($"  输出 '{result.Name}': 形状 [{dims}], 元素数: {tensor.Length}");
        }
        
        // Encoder-Adaptor 有两个输出：enc_output 和 adaptor_output
        // CTC 模型需要的是 enc_output (512 维)
        var resultList = results.ToList();
        
        // 查找 enc_output
        NamedOnnxValue? encOutput = null;
        foreach (var result in resultList)
        {
            if (result.Name == "enc_output")
            {
                encOutput = result;
                break;
            }
        }
        
        // 如果找不到 named output，使用第一个输出
        if (encOutput == null)
        {
            encOutput = resultList.First();
        }
        
        var output = encOutput.AsTensor<float>();
        var outputDims = string.Join(", ", output.Dimensions.ToArray());
        Console.WriteLine($"使用输出: '{encOutput.Name}', 形状: [{outputDims}]");
        
        return output.ToArray();
    }

    /// <summary>
    /// 运行 CTC 解码器
    /// </summary>
    private List<int> RunCtcDecoder(float[] encoderOutput)
    {
        var session = _modelLoader.GetCtcSession();
        
        // 打印 CTC 模型信息
        Console.WriteLine($"CTC 输入名称: [{string.Join(", ", session.InputMetadata.Keys)}]");
        Console.WriteLine($"CTC 输出名称: [{string.Join(", ", session.OutputMetadata.Keys)}]");
        
        // 从编码器输出推断维度
        // Encoder 输出应该是 [batch, time, 512]
        int encoderDim = 512;
        int totalElements = encoderOutput.Length;
        int timeSteps = totalElements / encoderDim;
        
        if (timeSteps <= 0 || totalElements % encoderDim != 0)
        {
            Console.WriteLine($"警告: 编码器输出维度不匹配。总元素: {totalElements}, 期望维度: {encoderDim}");
            Console.WriteLine($"实际计算: {totalElements} / {encoderDim} = {(float)totalElements/encoderDim}");
            return new List<int>();
        }
        
        Console.WriteLine($"CTC 输入: {timeSteps} 帧 x {encoderDim} 维");
        
        // 创建输入张量 [batch, time, encoder_dim]
        var inputTensor = new DenseTensor<float>(encoderOutput, new[] { 1, timeSteps, encoderDim });
        
        // 使用正确的输入名称 "enc_output"
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("enc_output", inputTensor)
        };

        using var results = session.Run(inputs);
        
        // 打印 CTC 输出信息
        Console.WriteLine($"CTC 输出数量: {results.Count()}");
        foreach (var result in results)
        {
            Console.WriteLine($"  输出 '{result.Name}': 类型={result.GetType().Name}");
            try
            {
                var intTensor = result.AsTensor<int>();
                var intDims = string.Join(", ", intTensor.Dimensions.ToArray());
                var intValues = string.Join(", ", intTensor.ToArray().Take(20));
                Console.WriteLine($"    INT 形状: [{intDims}], 元素数: {intTensor.Length}");
                Console.WriteLine($"    前 20 个值: [{intValues}]");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"    无法读取为 INT: {ex.Message}");
            }
            
            try
            {
                var floatTensor = result.AsTensor<float>();
                var floatDims = string.Join(", ", floatTensor.Dimensions.ToArray());
                Console.WriteLine($"    FLOAT 形状: [{floatDims}], 元素数: {floatTensor.Length}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"    无法读取为 FLOAT: {ex.Message}");
            }
        }
        
        // CTC 模型输出的是 indices (已经 argmax 后的结果)
        var output = results.First().AsTensor<int>();
        
        var ctcOutputDims = string.Join(", ", output.Dimensions.ToArray());
        Console.WriteLine($"CTC 输出形状: [{ctcOutputDims}], 元素数: {output.Length}");
        
        // Flatten 输出为一维数组
        var indices = output.ToArray();
        Console.WriteLine($"Flatten 后有 {indices.Length} 个 indices");
        if (indices.Length > 0)
        {
            Console.WriteLine($"前 20 个 indices: [{string.Join(", ", indices.Take(20))}]");
        }
        
        // 直接获取 token IDs
        var tokenIds = new List<int>();
        int prevTokenId = -1;
        
        for (int i = 0; i < indices.Length; i++)
        {
            int tokenId = indices[i];
            
            // CTC 去重：跳过连续的相同 token 和 blank (0)
            if (tokenId != 0 && tokenId != prevTokenId)
            {
                tokenIds.Add(tokenId);
            }
            
            prevTokenId = tokenId;
        }
        
        var tokenIdsArray = tokenIds.Take(30).ToArray();
        var tokenIdsStr = string.Join(", ", tokenIdsArray);
        Console.WriteLine($"解码后的 Token IDs ({tokenIds.Count} 个): [{tokenIdsStr}]");
        
        return tokenIds;
    }

    public void Dispose()
    {
        // 模型加载器负责释放 ONNX 会话
    }
}
