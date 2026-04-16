<div align="center">

# Convetpre



[![MIT License](https://img.shields.io/badge/License-MIT-red.svg?style=flat&labelColor=444444)](https://opensource.org/licenses/MIT)
[![.NET SDK](https://img.shields.io/badge/.NET-10-blue?style=flat&labelColor=444444&logo=dotnet&logoColor=white)](https://dotnet.microsoft.com/download)
[![C#](https://img.shields.io/badge/C%23-14-cray?style=flat&labelColor=444444&logo=csharp&logoColor=white)](https://learn.microsoft.com/dotnet/csharp/)
[![Namespace](https://img.shields.io/badge/Namespace-deplayeris.devloper.convetpre-purple?style=flat&labelColor=444444&logo=github&logoColor=white)](https://github.com/deplayeris/)

开源的Linux PC语音输入，完全使用Lingma插件开发。
</div>

## 🎈介绍

> [!WARNING]
> 还不能保证其跨平台能力(指是否能应用于其他非Linux-like系统平台)，请自行测试适配。<br>
> 作者（@Deplayer515）使用Deepin进行开发

开源的Linux PC语音输入，通过按F9键开始录音，松开F9键输入。

## 📦 安装说明

### 系统要求
- *.NET SDK版本* - 10
- *C#版本* - 14
- 推荐1100MB运行内存空间
- 图形环境能够提供更好的使用体验，建议搭配。

### 常规的编译方法

```bash
pip install onnxruntime numpy librosa scipy transformers torch --break-system-packages
sudo apt-get install xclip xdotool
dotnet publish --self-contained true -r linux-x64
# 上一条编译命令产出的产物可分发给其他没有标准.NET运行时的用户
```

编译完成后，在 `/bin/Release/net10.0/linux-x64` 目录下可以找到生成的编译产物文件。
可以直接运行 `Convetpre.` 文件。

## 📚 文档

开发者可以在 [`docs`](docs/) 文件夹中查看详细的开发文档和API说明。<br>

## 🤝 贡献指南

我们欢迎任何形式的贡献！请查看详细的 [贡献规范](./CONTRIBUTING.md) 了解完整的提交和PR规范。

### 快速开始

1. **Fork项目** 到你的GitHub账户
2. **克隆到本地**：
   ```bash
   git clone https://github.com/yourusername/convetpre.git
   cd convetpre
   ```
3. **创建功能分支**：
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **进行开发** 并遵循 [贡献规范](../coffeechat/CONTRIBUTING.md)
5. **提交更改** 并推送
6. **创建Pull Request"

### 文档说明

- **外部贡献文档**：位于源代码根目录（如本README、CONTRIBUTING.md等）
- **内部开发文档**：请写入 [`docs/`](docs/) 文件夹内

### 代码规范
- 使用Java 25语法特性
- 遵循NeoForge开发最佳实践
- 确保良好的代码文档和注释

## 📄 许可证与遵循协议

本项目采用 **MIT许可证**，详情请参见 [LICENSE](LICENSE) 文件。

```
/*
MIT License

Copyright (c) 2026 Deplayer

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
*/
```

## 📞 联系方式

- **作者**: Deplayer
- **邮箱**: deplayer515@hotmail.com
- **GitHub Issues**: [提交问题报告](https://github.com/deplayeris/coffeechat/issues)

## 🙏 致谢

感谢所有为这个项目做出贡献的开发者、社区教程大佬、使用者们！

---