# 智能出卷系统

## 安装依赖

```bash
pip install -r requirements.txt
```

## 设置环境变量

设置 SiliconFlow API 密钥：

```bash
set SILICONFLOW_API_KEY=your_api_key_here
```

## 运行应用

```bash
python app.py
```

访问 `http://localhost:7861` 使用界面。

## 功能说明

- 上传教材PDF文件
- 选择科目、题型和难度
- 使用 SiliconFlow API 生成试卷
- 查看试卷预览
- 导出为 Word 文档（.docx）