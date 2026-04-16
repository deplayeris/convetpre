namespace deplayer.developer.convetpre.Audio;

/// <summary>
/// 音频预处理器，将原始音频转换为 FunASR 模型所需的特征
/// </summary>
public class AudioPreprocessor
{
    private readonly int _sampleRate;
    private readonly int _frameLength; // 帧长度（毫秒）
    private readonly int _frameShift;  // 帧移（毫秒）
    private readonly int _nFft;        // FFT 点数
    private readonly int _nMels;       // Mel 滤波器数量

    public AudioPreprocessor(int sampleRate = 16000, int frameLength = 25, int frameShift = 10, 
        int nFft = 512, int nMels = 80)
    {
        _sampleRate = sampleRate;
        _frameLength = frameLength;
        _frameShift = frameShift;
        _nFft = nFft;
        _nMels = nMels;
    }

    /// <summary>
    /// 处理音频数据，提取特征
    /// </summary>
    /// <param name="audioData">归一化的音频数据</param>
    /// <returns>处理后的特征张量</returns>
    public float[] ProcessAudio(float[] audioData)
    {
        if (audioData == null || audioData.Length == 0)
        {
            throw new ArgumentException("音频数据不能为空");
        }

        Console.WriteLine($"正在处理音频数据: {audioData.Length} 个采样点");

        // 1. 预加重
        var preEmphasized = PreEmphasis(audioData);

        // 2. 分帧
        var frames = FrameSignal(preEmphasized);

        // 3. 加窗
        var windowedFrames = ApplyWindow(frames);

        // 4. FFT
        var fftResult = ComputeFFT(windowedFrames);

        // 5. 功率谱
        var powerSpectrum = ComputePowerSpectrum(fftResult);

        // 6. Mel 滤波器组
        var melSpectrum = ApplyMelFilterbank(powerSpectrum);

        // 7. 对数
        var logMel = LogMelSpectrum(melSpectrum);

        // 8. 展平为一维数组
        return Flatten(logMel);
    }

    /// <summary>
    /// 预加重处理
    /// </summary>
    private float[] PreEmphasis(float[] signal, float coefficient = 0.97f)
    {
        var result = new float[signal.Length];
        result[0] = signal[0];
        
        for (int i = 1; i < signal.Length; i++)
        {
            result[i] = signal[i] - coefficient * signal[i - 1];
        }
        
        return result;
    }

    /// <summary>
    /// 分帧
    /// </summary>
    private float[][] FrameSignal(float[] signal)
    {
        int frameSize = _sampleRate * _frameLength / 1000; // 帧长度（采样点数）
        int hopSize = _sampleRate * _frameShift / 1000;    // 帧移（采样点数）
        int numFrames = (signal.Length - frameSize) / hopSize + 1;

        var frames = new float[numFrames][];
        
        for (int i = 0; i < numFrames; i++)
        {
            frames[i] = new float[frameSize];
            Array.Copy(signal, i * hopSize, frames[i], 0, frameSize);
        }

        return frames;
    }

    /// <summary>
    /// 应用汉明窗
    /// </summary>
    private float[][] ApplyWindow(float[][] frames)
    {
        int frameSize = frames[0].Length;
        var window = new float[frameSize];
        
        // 生成汉明窗
        for (int i = 0; i < frameSize; i++)
        {
            window[i] = (float)(0.54 - 0.46 * Math.Cos(2 * Math.PI * i / (frameSize - 1)));
        }

        // 应用窗口
        var windowedFrames = new float[frames.Length][];
        for (int i = 0; i < frames.Length; i++)
        {
            windowedFrames[i] = new float[frameSize];
            for (int j = 0; j < frameSize; j++)
            {
                windowedFrames[i][j] = frames[i][j] * window[j];
            }
        }

        return windowedFrames;
    }

    /// <summary>
    /// 计算 FFT（简化版本，使用实数 FFT）
    /// </summary>
    private Complex[][] ComputeFFT(float[][] frames)
    {
        var result = new Complex[frames.Length][];
        
        for (int i = 0; i < frames.Length; i++)
        {
            result[i] = RealFFT(frames[i], _nFft);
        }
        
        return result;
    }

    /// <summary>
    /// 实数 FFT（简化实现）
    /// </summary>
    private Complex[] RealFFT(float[] signal, int nFft)
    {
        var complexSignal = new Complex[nFft];
        
        // 填充信号
        for (int i = 0; i < signal.Length && i < nFft; i++)
        {
            complexSignal[i] = new Complex(signal[i], 0);
        }

        // 简单的 DFT 实现（实际应用中应使用 FFT 库如 MathNet.Numerics）
        var result = new Complex[nFft / 2 + 1];
        for (int k = 0; k <= nFft / 2; k++)
        {
            Complex sum = Complex.Zero;
            for (int n = 0; n < nFft; n++)
            {
                double angle = -2 * Math.PI * k * n / nFft;
                sum += complexSignal[n] * Complex.FromPolarCoordinates(1, angle);
            }
            result[k] = sum;
        }

        return result;
    }

    /// <summary>
    /// 计算功率谱
    /// </summary>
    private float[][] ComputePowerSpectrum(Complex[][] fftResult)
    {
        var powerSpectrum = new float[fftResult.Length][];
        
        for (int i = 0; i < fftResult.Length; i++)
        {
            powerSpectrum[i] = new float[fftResult[i].Length];
            for (int j = 0; j < fftResult[i].Length; j++)
            {
                powerSpectrum[i][j] = (float)(fftResult[i][j].Magnitude * fftResult[i][j].Magnitude);
            }
        }
        
        return powerSpectrum;
    }

    /// <summary>
    /// 应用 Mel 滤波器组
    /// </summary>
    private float[][] ApplyMelFilterbank(float[][] powerSpectrum)
    {
        // 简化的 Mel 滤波器组实现
        var melSpectrum = new float[powerSpectrum.Length][];
        
        for (int i = 0; i < powerSpectrum.Length; i++)
        {
            melSpectrum[i] = new float[_nMels];
            
            // 这里应该实现完整的 Mel 滤波器组
            // 为了简化，我们直接使用功率谱的前 nMels 个点
            int length = Math.Min(powerSpectrum[i].Length, _nMels);
            Array.Copy(powerSpectrum[i], melSpectrum[i], length);
        }
        
        return melSpectrum;
    }

    /// <summary>
    /// 计算对数 Mel 谱
    /// </summary>
    private float[][] LogMelSpectrum(float[][] melSpectrum)
    {
        var logMel = new float[melSpectrum.Length][];
        
        for (int i = 0; i < melSpectrum.Length; i++)
        {
            logMel[i] = new float[melSpectrum[i].Length];
            for (int j = 0; j < melSpectrum[i].Length; j++)
            {
                // 添加小的常数避免 log(0)
                logMel[i][j] = (float)Math.Log(Math.Max(melSpectrum[i][j], 1e-10));
            }
        }
        
        return logMel;
    }

    /// <summary>
    /// 将二维数组展平为一维数组
    /// </summary>
    private float[] Flatten(float[][] array2D)
    {
        int totalLength = 0;
        foreach (var arr in array2D)
        {
            totalLength += arr.Length;
        }

        var result = new float[totalLength];
        int index = 0;
        
        foreach (var arr in array2D)
        {
            Array.Copy(arr, 0, result, index, arr.Length);
            index += arr.Length;
        }

        return result;
    }
}

/// <summary>
/// 复数结构（用于 FFT 计算）
/// </summary>
public struct Complex
{
    public double Real { get; }
    public double Imaginary { get; }
    
    public double Magnitude => Math.Sqrt(Real * Real + Imaginary * Imaginary);
    
    public static Complex Zero => new Complex(0, 0);
    
    public Complex(double real, double imaginary)
    {
        Real = real;
        Imaginary = imaginary;
    }
    
    public static Complex FromPolarCoordinates(double magnitude, double phase)
    {
        return new Complex(magnitude * Math.Cos(phase), magnitude * Math.Sin(phase));
    }
    
    public static Complex operator +(Complex a, Complex b)
    {
        return new Complex(a.Real + b.Real, a.Imaginary + b.Imaginary);
    }
    
    public static Complex operator *(Complex a, Complex b)
    {
        return new Complex(
            a.Real * b.Real - a.Imaginary * b.Imaginary,
            a.Real * b.Imaginary + a.Imaginary * b.Real
        );
    }
}
