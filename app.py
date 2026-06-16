"""
Main Application - Gradio UI for Intelligent Exam Generation System
"""
import gradio as gr
import os
import tempfile
from typing import Dict
from datetime import datetime
from agent import ExamGenerationAgent
from config import Config


class ExamGenerationApp:
    """Gradio application for exam generation"""

    def __init__(self):
        self.agent = None
        self.exam_data = None
        self.temp_pdf_path = None
        self.available_providers = Config.get_available_providers()
        self.current_provider = Config.get_api_provider() or "siliconflow"

    def init_agent(self, provider: str = None, model: str = None):
        """Initialize exam generation agent"""
        if not provider:
            provider = self.current_provider

        if not provider or not Config.get_available_providers().get(provider):
            raise ValueError("不支持的API提供商或API密钥未设置")

        if provider == "siliconflow":
            if not Config.SILICONFLOW_API_KEY:
                raise ValueError("请设置 SILICONFLOW_API_KEY")
            api_key = Config.SILICONFLOW_API_KEY
        else:
            raise ValueError(f"不支持的API提供商: {provider}")

        self.agent = ExamGenerationAgent(api_key, provider, model)
        self.current_provider = provider

    def process_pdf(
        self,
        pdf_file,
        subject,
        cb_choice,
        cb_fill,
        cb_essay,
        choice_count,
        fill_count,
        essay_count,
        difficulty,
        provider: str = None,
        model: str = None,
    ):
        """Main processing function"""
        try:
            print("process_pdf called")
            question_types = []
            if cb_choice:
                question_types.append("choice")
            if cb_fill:
                question_types.append("fill")
            if cb_essay:
                question_types.append("essay")

            question_counts = {
                "choice": int(choice_count) if cb_choice else 0,
                "fill": int(fill_count) if cb_fill else 0,
                "essay": int(essay_count) if cb_essay else 0,
            }

            # Initialize agent if not already done or if provider/model changed
            if not self.agent or provider != self.current_provider or model != self.agent.model_name:
                self.init_agent(provider, model)

            # Get PDF file path
            if pdf_file is None:
                return None, "请上传教材PDF文件", "", "", ""

            # Gradio File component provides a dict with path/name or a string path
            pdf_path = None
            if isinstance(pdf_file, str):
                if os.path.isfile(pdf_file):
                    pdf_path = pdf_file
                else:
                    raise ValueError(f"上传的PDF路径无效: {pdf_file}")
            elif isinstance(pdf_file, dict):
                pdf_path = pdf_file.get("path") or pdf_file.get("name")
                if not pdf_path or not os.path.isfile(pdf_path):
                    raise ValueError("无法从上传的PDF参数中读取文件路径")
            elif isinstance(pdf_file, (bytes, bytearray)):
                # 如果是字节流，需要保存到临时文件
                # 使用固定的临时目录和基于内容的文件名
                import hashlib
                content_hash = hashlib.md5(pdf_file).hexdigest()
                temp_dir = os.path.join(os.getcwd(), '.rag_cache', 'uploads')
                os.makedirs(temp_dir, exist_ok=True)
                pdf_path = os.path.join(temp_dir, f"{content_hash}.pdf")
                
                # 只有当文件不存在时才写入
                if not os.path.exists(pdf_path):
                    with open(pdf_path, 'wb') as f:
                        f.write(pdf_file)
                    print(f"[App] 保存上传的 PDF 到: {pdf_path}")
                else:
                    print(f"[App] 使用已存在的 PDF: {pdf_path}")
            else:
                raise ValueError(f"不支持的PDF输入类型: {type(pdf_file)}")
            
            self.temp_pdf_path = pdf_path
            print(f"[App] 使用 PDF 文件: {pdf_path}")

            # Generate exam
            result = self.agent.generate_exam_v2(
                pdf_path=self.temp_pdf_path,
                subject=subject,
                question_types=question_types,
                question_counts=question_counts,
                difficulty=difficulty
            )

            if not result['success']:
                return None, f"生成失败: {result['error']}", "", "", ""

            self.exam_data = result['exam_data']

            # Format preview
            preview = self._format_preview(result['exam_data'])

            return (
                f"✅ 成功生成试卷！共 {result['question_count']} 题",
                preview,
                self.exam_data['question_stats']['choice'],
                self.exam_data['question_stats']['fill'],
                self.exam_data['question_stats']['essay']
            )

        except Exception as e:
            return None, f"发生错误: {str(e)}", "", "", ""

    def _format_preview(self, exam_data):
        """Format exam preview for display"""
        import re
        
        preview = f"# {exam_data['subject']} 试卷预览\n\n"
        preview += f"**难度**: {exam_data['difficulty']}\n\n"
        preview += f"**生成时间**: {exam_data['date']}\n\n"
        preview += "## 题目列表\n\n"

        for i, q in enumerate(exam_data['questions'][:5], 1):  # Show first 5 questions
            preview += f"### {i}. "

            if q['type'] == 'choice':
                preview += "选择题\n"
                preview += f"**题干**: {q['question']}\n\n"
                preview += "**选项**:\n"
                for j, option in enumerate(q['options'], 1):
                    # 清洗选项：移除可能存在的 A、B、C、D 前缀
                    cleaned_option = re.sub(r'^[A-D][\.、\s]+', '', str(option).strip())
                    preview += f"  {chr(64 + j)}. {cleaned_option}\n"
                preview += f"**答案**: {q['answer']}\n\n"
            elif q['type'] == 'fill':
                preview += "填空题\n"
                preview += f"**题干**: {q['question']}\n\n"
                preview += f"**答案**: {q['answer']}\n\n"
            elif q['type'] == 'essay':
                preview += "简答题\n"
                preview += f"**题干**: {q['question']}\n\n"
                preview += f"**答案要点**:\n{q['answer']}\n\n"

            preview += "---\n\n"

        if len(exam_data['questions']) > 5:
            preview += f"...（共 {len(exam_data['questions'])} 题，仅显示前5题）"

        return preview

    def export_exam(self):
        """Export exam to Word format"""
        if not self.exam_data:
            return None, "请先生成试卷"

        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{self.exam_data['subject']}_{timestamp}.docx"

            self.agent.export_to_word(self.exam_data, filename)
            return filename, f"Word试卷已生成: {filename}"

        except Exception as e:
            return None, f"导出失败: {str(e)}"




def create_ui():
    """Create Gradio interface"""
    app = ExamGenerationApp()

    with gr.Blocks(title="智能出卷系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 📚 智能出卷系统")
        gr.Markdown("上传教材PDF，AI自动生成试卷")

        with gr.Row():
            # Left column - Input
            with gr.Column(scale=1):
                gr.Markdown("## 📁 教材上传")
                pdf_input = gr.File(
                    file_types=[".pdf"],
                    label="上传教材PDF",
                    height=200
                )

                gr.Markdown("## 📝 基本信息")
                subject_input = gr.Textbox(
                    label="科目名称",
                    placeholder="例如：高等数学、大学物理",
                    value="高等数学"
                )

                gr.Markdown("## 🎯 题型设置")

                # Question types
                choice_cb = gr.Checkbox(
                    label="选择题",
                    value=True
                )
                fill_cb = gr.Checkbox(
                    label="填空题",
                    value=True
                )
                essay_cb = gr.Checkbox(
                    label="简答题",
                    value=False
                )

                # Question counts
                choice_count = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=5,
                    step=1,
                    label="选择题数量"
                )
                fill_count = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=3,
                    step=1,
                    label="填空题数量"
                )
                essay_count = gr.Slider(
                    minimum=1,
                    maximum=5,
                    value=2,
                    step=1,
                    label="简答题数量"
                )

                # Difficulty
                difficulty = gr.Radio(
                    choices=["简单", "中等", "困难"],
                    value="中等",
                    label="难度选择"
                )

                # API Provider and Model Selection
                gr.Markdown("## 🤖 API设置")

                # Provider selection
                # If API key isn't set, `available_providers` may be empty.
                # Ensure `choices` is never empty, otherwise Gradio can crash while building API schema.
                provider_choices = list(app.available_providers.keys()) or [app.current_provider]
                provider_select = gr.Dropdown(
                    choices=provider_choices,
                    value=app.current_provider if app.current_provider in provider_choices else provider_choices[0],
                    label="API提供商",
                    interactive=True,
                    allow_custom_value=True,
                )

                # Model selection (will be updated based on provider)
                model_select = gr.Dropdown(
                    choices=Config.get_model_list(app.current_provider),
                    value=Config.MODEL_CONFIGS[app.current_provider]["default_model"],
                    label="模型选择",
                    interactive=True
                )

                # Update models when provider changes
                def on_provider_change(provider):
                    models = Config.get_model_list(provider)
                    default_model = Config.MODEL_CONFIGS[provider]["default_model"]
                    return {
                        model_select: gr.Dropdown(
                            choices=models,
                            value=default_model,
                            interactive=True
                        )
                    }

                provider_select.change(
                    on_provider_change,
                    inputs=[provider_select],
                    outputs=[model_select]
                )

                # Generate button
                generate_btn = gr.Button(
                    "🚀 开始出题",
                    variant="primary",
                    size="lg"
                )

            # Right column - Output
            with gr.Column(scale=1):
                gr.Markdown("## 📊 生成结果")

                status_output = gr.Textbox(
                    label="状态信息",
                    interactive=False,
                    lines=2
                )

                preview_output = gr.Markdown(
                    label="试卷预览",
                    value="等待生成..."
                )

                # Statistics
                with gr.Row():
                    choice_stats = gr.Number(
                        label="选择题",
                        interactive=False,
                        value=0
                    )
                    fill_stats = gr.Number(
                        label="填空题",
                        interactive=False,
                        value=0
                    )
                    essay_stats = gr.Number(
                        label="简答题",
                        interactive=False,
                        value=0
                    )

                gr.Markdown("## 💾 导出选项")

                export_word_btn = gr.Button("📄 导出为Word", variant="primary", size="lg")

                export_output = gr.Textbox(
                    label="导出结果",
                    interactive=False,
                    lines=2
                )

                # File download
                file_output = gr.File(label="下载文件")

        # Event handlers
        generate_btn.click(
            app.process_pdf,
            inputs=[
                pdf_input,
                subject_input,
                choice_cb,
                fill_cb,
                essay_cb,
                choice_count,
                fill_count,
                essay_count,
                difficulty,
                provider_select,
                model_select
            ],
            outputs=[
                status_output,
                preview_output,
                choice_stats,
                fill_stats,
                essay_stats
            ]
        )

        export_word_btn.click(
            app.export_exam,
            outputs=[file_output, export_output]
        )


        # Auto-update question counts based on checkboxes
        def update_counts(cb_choice, cb_fill, cb_essay):
            return {
                choice_count: 5 if cb_choice else 0,
                fill_count: 3 if cb_fill else 0,
                essay_count: 2 if cb_essay else 0
            }

        choice_cb.change(
            update_counts,
            inputs=[choice_cb, fill_cb, essay_cb],
            outputs=[choice_count, fill_count, essay_count]
        )
        fill_cb.change(
            update_counts,
            inputs=[choice_cb, fill_cb, essay_cb],
            outputs=[choice_count, fill_count, essay_count]
        )
        essay_cb.change(
            update_counts,
            inputs=[choice_cb, fill_cb, essay_cb],
            outputs=[choice_count, fill_count, essay_count]
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=True,
        show_error=True,
    )