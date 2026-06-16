"""
Exam Generation Agent - Core logic for intelligent exam generation
"""
import json
import random
import requests
import re
from typing import List, Dict, Any
from config import Config
from datetime import datetime

try:
    from rag import RAGSystem
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("RAG 模块未找到，将使用原有检索方法")

class ExamGenerationAgent:
    """AI Agent for intelligent exam generation from textbooks"""

    _STRICT_JSON_SUFFIX_MINIMAX_M25 = (
        "注意：禁止输出任何开场白，直接输出以 [ 开头的 JSON 数组，否则程序会崩溃。"
    )

    def __init__(self, api_key: str, api_provider: str = "siliconflow", model_name: str = None):
        self.api_provider = api_provider
        self.model_name = model_name or Config.MODEL_CONFIGS[api_provider]["default_model"]
        self.rag = None  # 初始化 RAG 为 None

        if api_provider == "siliconflow":
            self.api_key = api_key
            self.base_url = "https://api.siliconflow.cn/v1"
            self.headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
        else:
            raise ValueError(f"不支持的API提供商: {api_provider}")

    def generate_exam_v2(self, pdf_path: str, subject: str, question_types: List[str],
                        question_counts: Dict[str, int], difficulty: str,
                        api_provider: str = None, model_name: str = None) -> Dict[str, Any]:
        """Generate exam from textbook PDF"""
        self.api_provider = api_provider or self.api_provider
        self.model_name = model_name or self.model_name

        print(f"Starting exam generation for {subject}")
        print(f"Provider: {self.api_provider}, Model: {self.model_name}")
        print(f"Difficulty: {difficulty}")

        try:
            # Step 1: Extract PDF content
            print("\nStep 1: Extracting PDF content...")
            content = self._extract_pdf_text(pdf_path)

            # 初始化 RAG 系统（如果可用）
            if RAG_AVAILABLE:
                try:
                    self.rag = RAGSystem(api_key=self.api_key, pdf_path=pdf_path)
                    if not self.rag.load_or_build_index():
                        print("RAG 索引构建失败，将使用原有检索方法")
                        self.rag = None
                except Exception as e:
                    print(f"RAG 初始化失败: {e}")
                    self.rag = None
                    
            analysis = self._analyze_pdf_structure(content)
            print(f"Extracted {len(content)} characters, {len(analysis['chapters'])} chapters")

            # Step 2: Generate ALL questions in one API call
            print("\nStep 2: Generating all questions in one request...")
            all_questions = self._generate_questions(
                content, analysis, subject, question_types, question_counts, difficulty
            )
            print(f"Generated {len(all_questions)} questions")

            # Step 3: Self-check and validation
            print("\nStep 3: Validating questions...")
            validated_questions = self._validate_questions(all_questions)
            print(f"Validated {len(validated_questions)} questions")

            # Step 4: Format exam data
            exam_data = self._format_exam_data(
                subject, difficulty, validated_questions
            )

            return {
                'success': True,
                'exam_data': exam_data,
                'question_count': len(validated_questions),
                'analysis': analysis
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'message': f"Failed to generate exam: {str(e)}"
            }

    def _normalize_ai_text(self, response_text: str) -> str:
        """Remove common wrappers (e.g., markdown fences) from model output."""
        if response_text is None:
            return ""

        text = str(response_text).strip()

        # Remove markdown code fences commonly returned by LLMs
        # e.g. ```json\n{...}\n``` or ```\n{...}\n```
        text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()
        return text

    def _parse_ai_json(self, response_text: str) -> List[Dict[str, Any]]:
        """Parse model output into JSON with enhanced extraction and error handling.

        关键修复：
        1. 使用 strict=False 让 json.loads 自动处理大多数非法控制字符
        2. 只在 JSON 字符串内部清理真实的换行符（智能引号清理）
        3. 不再全局替换，避免破坏 JSON 结构
        """
        print("--- 原始 AI 返回内容 ---")
        print(response_text)

        # Step 1: Normalize - strip markdown fences
        text = self._normalize_ai_text(response_text)

        # Step 2: Use regex to extract JSON array or object (prefer array first)
        # 修复：使用非贪婪匹配，并优先从第一个 [ 截取到最后一个 ]，避免贪婪吞掉多余内容
        array_start = text.find('[')
        array_end = text.rfind(']')
        obj_start = text.find('{')
        obj_end = text.rfind('}')

        if array_start != -1 and array_end != -1 and array_end > array_start:
            json_text = text[array_start:array_end + 1].strip()
        elif obj_start != -1 and obj_end != -1 and obj_end > obj_start:
            json_text = text[obj_start:obj_end + 1].strip()
        else:
            print("--- JSON 提取失败，原始内容如下 ---")
            print(response_text)
            raise ValueError("模型返回内容中未找到可解析的 JSON 结构（缺少 [...] 或 {...}）")

        # Step 3: Smart cleanup - only process LITERAL (unescaped) newlines inside JSON string values
        # 修复：仅替换字符串内真实换行符，跳过已经合法转义的 \n，避免双重转义
        def clean_string_content(match):
            """Clean only real newlines inside JSON string values, preserve existing escape sequences."""
            content = match.group(1)
            # 将真实换行符替换为转义序列（注意：已有的 \\n 不受影响，因为 re.sub 匹配的是原始字节）
            cleaned = []
            i = 0
            while i < len(content):
                if content[i] == '\\' and i + 1 < len(content):
                    # 已转义序列，原样保留（如 \n \t \" 等）
                    cleaned.append(content[i:i+2])
                    i += 2
                elif content[i] == '\r' and i + 1 < len(content) and content[i+1] == '\n':
                    cleaned.append('\\n')
                    i += 2
                elif content[i] in ('\r', '\n'):
                    cleaned.append('\\n')
                    i += 1
                else:
                    cleaned.append(content[i])
                    i += 1
            return f'"{"".join(cleaned)}"'

        # 匹配 JSON 字符串：双引号开头，内部处理转义，双引号结尾
        # 这个正则处理简单字符串内容（不包含复杂嵌套）
        json_text = re.sub(r'"((?:[^"\\]|\\.)*)"', clean_string_content, json_text)

        # Step 4: Remove trailing commas
        json_text = re.sub(r',\s*}', '}', json_text)
        json_text = re.sub(r',\s*\]', ']', json_text)

        # Step 5: Parse with strict=False to tolerate remaining control characters
        try:
            result = json.loads(json_text, strict=False)

            # If it's a single object, wrap it in a list
            if isinstance(result, dict):
                return [result]
            return result

        except json.JSONDecodeError as e:
            print(f"--- JSON 解析失败，错误信息: {e} ---")
            print("--- 清理后的 JSON 文本如下 ---")
            print(json_text[:2000])  # 限制输出长度避免刷屏
            raise ValueError(f"JSON 解析失败: {str(e)}。请检查模型返回的 JSON 格式是否正确。") from e

    def _generate_questions(self, content: str, analysis: Dict,
                           subject: str, question_types: List[str],
                           question_counts: Dict[str, int],
                           difficulty: str) -> List[Dict]:
        """Generate ALL questions in a single API call"""
        questions = []

        # Calculate total questions requested
        total = sum(question_counts.get(qt, 0) for qt in question_types)
        if total == 0:
            return questions

        print(f"\n=== 一次性生成所有题目，总数: {total} ===")

        relevant_content = self._extract_relevant_content(content, subject, difficulty)

        prompt = self._build_unified_prompt(
            question_types, relevant_content, analysis, difficulty, subject, question_counts
        )

        print(f"--- Prompt 长度: {len(prompt)} ---")

        response = self._call_siliconflow_api(prompt)
        try:
            response_text = response.json()['choices'][0]['message']['content']
            print(f"--- 收到 AI 响应，长度: {len(response_text)} ---")

            question_data_list = self._parse_ai_json(response_text)
            print(f"--- 成功解析 {len(question_data_list)} 道题目 ---")

            for q_data in question_data_list:
                if self._validate_question_data(q_data):
                    questions.append(q_data)
                    print(f"  ✓ 添加 {q_data.get('type', '?')} 题目验证通过")
                else:
                    print(f"  ✗ 题目验证失败: {q_data}")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            print(f"--- 解析题目失败: {type(e).__name__}: {e} ---")
            print("--- 失败的响应内容 ---")
            try:
                response_text = response.json()['choices'][0]['message']['content']
                print(response_text)
            except Exception:
                print("无法获取响应内容")

        return questions

    def _extract_relevant_content(self, content: str, subject: str, difficulty: str) -> str:
        """使用 RAG 检索相关内容，失败时回退到关键词过滤"""
        # 尝试使用 RAG
        if hasattr(self, 'rag') and self.rag:
            query = f"{subject} {difficulty} 知识点 重点"
            try:
                retrieved = self.rag.retrieve_context(query, top_k=10)
                if retrieved and len(retrieved) > 200:
                    print(f"RAG 检索到 {len(retrieved)} 字符的相关内容")
                    return retrieved
                else:
                    print("RAG 检索结果不足，回退到关键词过滤")
            except Exception as e:
                print(f"RAG 检索失败: {e}，回退到关键词过滤")
        
        # 原有的关键词过滤逻辑（保持不变）
        subject_keywords = {
            "数学": ["公式", "定理", "计算", "证明", "函数", "方程"],
            "物理": ["定律", "公式", "实验", "现象", "原理"],
            "化学": ["反应", "方程", "元素", "化合物", "实验"],
            "生物": ["细胞", "基因", "进化", "生态", "生物"],
            "语文": ["修辞", "语法", "文学", "文章", "阅读"],
            "英语": ["语法", "词汇", "句型", "阅读", "写作"],
        }
        keywords = subject_keywords.get(subject, ["知识点", "内容", "概念"])
        relevant_lines = []
        lines = content.split('\n')
        for line in lines:
            if any(keyword in line for keyword in keywords):
                relevant_lines.append(line)
        return '\n'.join(relevant_lines[:100])

    def _build_unified_prompt(self, question_types: List[str], content: str,
                              analysis: Dict, difficulty: str, subject: str,
                              question_counts: Dict[str, int]) -> str:
        """Build a single unified prompt to generate ALL question types at once."""
        # 1. 构建章节信息
        chapter_info = ""
        if analysis['chapters']:
            chapter_titles = [ch['title'] for ch in analysis['chapters'][:3]]
            chapter_info = f"主要章节：{', '.join(chapter_titles)}"

        # 2. 构建各题型的要求和示例
        type_instructions = []
        type_examples = []
        total = 0

        if "choice" in question_types and question_counts.get("choice", 0) > 0:
            count = question_counts["choice"]
            total += count
            type_instructions.append(
                f"- 选择题 {count} 道：4个选项（A/B/C/D），1个正确答案，选项要有一定迷惑性。答案格式必须为\"选项字母. 选项内容\"（例如：\"A. 牛顿第一定律\"）。\n  **注意：options 数组中的选项纯文本即可，绝对不要包含 A、B、C、D 等前缀标号。**"
            )
            type_examples.append(
                '{"type": "choice", "question": "题干", "options": ["选项内容A", "选项内容B", "选项内容C", "选项内容D"], "answer": "A. 选项内容A", "explanation": "答案解析"}'
            )

        if "fill" in question_types and question_counts.get("fill", 0) > 0:
            count = question_counts["fill"]
            total += count
            type_instructions.append(
                f"- 填空题 {count} 道：填空题必须提供完整的、有语境的句子，将关键词或核心概念用\"________\"替代，不能是孤立的词或短语。例如：\"在牛顿第二定律中，物体的加速度与所受的________成正比，与物体的质量成反比。\"而不是\"________：牛顿第二定律的公式\""
            )
            type_examples.append(
                '{"type": "fill", "question": "在牛顿第二定律中，物体的加速度与所受的________成正比。", "answer": "合外力", "explanation": "答案解析"}'
            )

        if "essay" in question_types and question_counts.get("essay", 0) > 0:
            count = question_counts["essay"]
            total += count
            type_instructions.append(
                f"- 简答题 {count} 道：考察理解深度，答案层次分明，3-5个要点"
            )
            type_examples.append(
                '{"type": "essay", "question": "问题", "answer": "答案要点1\\n答案要点2\\n答案要点3", "explanation": "答案解析"}'
            )

        type_instructions_str = "\n".join(type_instructions)
        type_examples_str = ",\n".join(type_examples)

        prompt = f"""作为{subject}专家，基于以下教材内容，一次性生成所有题目。

## 题目要求
难度：{difficulty}
总共需要 {total} 道题，具体如下：
{type_instructions_str}

## 通用规则（严格遵守，否则程序会崩溃）
1. 紧扣教材内容，深入理解知识体系
2. 严格要求：你必须且只能返回恰好 {total} 道题，不能多也不能少
3. 返回格式为 JSON 数组：[{{题目1}}, {{题目2}}, ...]，数组长度必须等于 {total}
4. 禁止做任何 Markdown 格式化（不要用 ```json 包裹）
5. 禁止在 JSON 字符串值内部使用真实换行符，如需换行请直接写成 \\n 字符
6. 禁止在 JSON 前后添加任何说明文字，直接返回以 [ 开头的 JSON 数组

## 【核心约束】知识点互斥与防泄题原则（必须严格遵守）
1. **知识点互斥原则**：你生成的每一道题目（包括选择、填空、判断、简答等）必须考查上下文中【完全不同】的知识点。同一个概念、定义、公式、术语绝对不允许在不同题目中重复出现。
   - 例如：如果选择题考查了"机器学习三要素"，那么填空题、简答题等其他任何题目都不能再涉及"三要素"这个概念。
   - 每道题必须聚焦于一个独立的、不重叠的知识点。

2. **防泄题原则**：严禁在某一道题的题干、选项或解析中，直接或间接泄露其他题目的答案。
   - 题目之间必须完全独立，不能互为答案或提示。
   - 例如：第1题的选项中不能出现第2题的答案关键词。

3. **覆盖广泛原则**：请尽量均匀地从提供的教材内容的不同段落、不同章节中提取考点。
   - 避免所有题目都集中在同一个章节或同一个主题。
   - 优先选择教材中的核心概念、重要定理、关键公式等不同维度的知识点。

4. **生成策略建议**：
   - 在开始生成前，先在心中规划好 {total} 个完全不同的知识点。
   - 确保每个知识点之间没有交集或重叠。
   - 按照规划的知识点列表，逐一生成对应的题目。

{chapter_info}
教材内容：
{content}

请返回JSON格式的题目（共{total}道）：
[{type_examples_str}]
"""
        return prompt

    def _validate_question_data(self, question_data: Dict) -> bool:
        """Validate generated question data"""
        required_fields = ['type', 'question', 'answer']

        if not all(field in question_data for field in required_fields):
            print(f"--- 验证失败：缺少必需字段 {required_fields} ---")
            print(f"题目数据: {question_data}")
            return False

        # Validate question type
        if question_data['type'] not in ['choice', 'fill', 'essay']:
            print(f"--- 验证失败：无效的题目类型 {question_data['type']} ---")
            return False

        # Validate content
        if not question_data['question'].strip():
            print(f"--- 验证失败：题干为空 ---")
            return False

        if not question_data['answer'].strip():
            print(f"--- 验证失败：答案为空 ---")
            return False

        # For choice questions, validate and clean options
        if question_data['type'] == 'choice':
            options = question_data.get('options', [])
            answer = question_data.get('answer', '')
            if len(options) != 4:
                print(f"--- 验证失败：选择题选项数量不正确 ---")
                return False
            
            # 清洗选项：移除可能存在的 A、B、C、D 前缀
            cleaned_options = []
            for opt in options:
                # 使用正则移除类似 "A. " "A、" "A " 的前缀
                cleaned = re.sub(r'^[A-D][\.、\s]+', '', str(opt).strip())
                cleaned_options.append(cleaned)
            question_data['options'] = cleaned_options
            
            # 验证答案格式：可以是 "A. 选项内容" 或单独的 "A" 或完整选项内容
            if not answer:
                print(f"--- 验证失败：答案为空 ---")
                return False

        return True

    def _validate_questions(self, questions: List[Dict]) -> List[Dict]:
        """Validate and deduplicate questions"""
        validated = []
        seen_questions = set()
        seen_keywords = set()  # 用于检测知识点重复

        for q in questions:
            # Check for duplicates
            question_hash = hash(q['question'])
            if question_hash in seen_questions:
                continue
            seen_questions.add(question_hash)

            # Validate data
            if self._validate_question_data(q):
                # 检测知识点重复（简单实现：提取关键词）
                keywords = self._extract_keywords(q)
                overlap = keywords & seen_keywords
                if overlap:
                    print(f"⚠️  警告：题目可能存在知识点重复，重复关键词: {overlap}")
                    print(f"   题干: {q['question'][:50]}...")
                
                seen_keywords.update(keywords)
                validated.append(q)

        # Sort by type for better organization
        validated.sort(key=lambda x: ['choice', 'fill', 'essay'].index(x['type']))

        return validated
    
    def _extract_keywords(self, question: Dict) -> set:
        """提取题目中的关键词，用于检测知识点重复"""
        import re
        
        text = question['question']
        # 如果是选择题，也包含选项文本
        if question['type'] == 'choice' and 'options' in question:
            text += ' ' + ' '.join(question['options'])
        
        # 简单的关键词提取：去除标点符号，提取长度>=2的词
        # 移除常见的停用词
        stopwords = {'是', '的', '了', '在', '和', '与', '或', '等', '中', '为', '有', '以', '及', '对', '从', '到', '由', '被', '把', '将', '可以', '能够', '什么', '如何', '哪个', '哪些', '下列', '以下', '关于', '根据', '按照', '通过', '采用', '使用', '进行', '实现', '完成', '包括', '属于', '称为', '叫做'}
        
        # 提取中文词（简单分词：连续的中文字符）
        words = re.findall(r'[\u4e00-\u9fa5]{2,}', text)
        keywords = {w for w in words if w not in stopwords and len(w) >= 2}
        
        return keywords

    def _format_exam_data(self, subject: str, difficulty: str, questions: List[Dict]) -> Dict:
        """Format final exam data"""
        return {
            'subject': subject,
            'difficulty': difficulty,
            'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'questions': questions,
            'question_stats': {
                'choice': len([q for q in questions if q['type'] == 'choice']),
                'fill': len([q for q in questions if q['type'] == 'fill']),
                'essay': len([q for q in questions if q['type'] == 'essay']),
                'total': len(questions)
            }
        }

    def export_to_word(self, exam_data: Dict, output_path: str) -> str:
        """Export exam to Word format"""
        try:
            from docx import Document
            from docx.shared import Pt
            from docx.enum.text import WD_ALIGN_PARAGRAPH
            from docx.oxml.ns import qn

            doc = Document()

            # Set global font to Microsoft YaHei
            style = doc.styles['Normal']
            font = style.font
            font.name = 'Microsoft YaHei'
            font.size = Pt(12)
            # Set East Asian font for proper Chinese display
            font._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')

            # Title
            title = doc.add_heading(exam_data['subject'] + ' 试卷', level=1)
            title.alignment = WD_ALIGN_PARAGRAPH.CENTER

            # Metadata
            doc.add_paragraph(f"难度: {exam_data['difficulty']}")
            doc.add_paragraph(f"生成时间: {exam_data['date']}")
            doc.add_paragraph()

            # Questions
            for i, q in enumerate(exam_data['questions'], 1):
                # Add bold question number
                p = doc.add_paragraph()
                p.add_run(f"第 {i} 题").bold = True

                if q['type'] == 'choice':
                    doc.add_paragraph("选择题")
                    doc.add_paragraph(q['question'])
                    for j, option in enumerate(q['options'], 1):
                        # 再次清洗选项，确保没有前缀标号
                        cleaned_option = re.sub(r'^[A-D][\.、\s]+', '', str(option).strip())
                        doc.add_paragraph(f"{chr(64 + j)}. {cleaned_option}")
                    doc.add_paragraph(f"答案: {q['answer']}")
                    if q.get('explanation'):
                        doc.add_paragraph(f"解析: {q['explanation']}")
                elif q['type'] == 'fill':
                    doc.add_paragraph("填空题")
                    doc.add_paragraph(q['question'])
                    doc.add_paragraph(f"答案: {q['answer']}")
                    if q.get('explanation'):
                        doc.add_paragraph(f"解析: {q['explanation']}")
                elif q['type'] == 'essay':
                    doc.add_paragraph("简答题")
                    doc.add_paragraph(q['question'])
                    doc.add_paragraph(f"答案要点: {q['answer']}")
                    if q.get('explanation'):
                        doc.add_paragraph(f"解析: {q['explanation']}")

                doc.add_paragraph()

            doc.save(output_path)
            return output_path

        except ImportError:
            raise ImportError("请安装 python-docx: pip install python-docx")
        except Exception as e:
            raise Exception(f"导出失败: {str(e)}")

    def _call_siliconflow_api(self, prompt: str):
        """Call SiliconFlow API"""
        if self.model_name == "Pro/MiniMaxAI/MiniMax-M2.5":
            prompt = f"{prompt.rstrip()}\n\n{self._STRICT_JSON_SUFFIX_MINIMAX_M25}\n"

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 8000
        }

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=payload
        )
        response.raise_for_status()
        return response

    def _extract_pdf_text(self, pdf_path: str) -> str:
        """Simple PDF text extraction"""
        import PyPDF2

        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"PDF extraction error: {e}")
            return ""

        return text

    def _analyze_pdf_structure(self, content: str) -> Dict:
        """Analyze PDF structure"""
        # Simple chapter detection
        chapters = []
        key_concepts = set()

        lines = content.split('\n')
        for line in lines:
            # Simple chapter detection (starts with Chapter or numbers)
            if any(word in line.lower() for word in ['chapter', '第', '章']):
                chapters.append({
                    'title': line.strip(),
                    'content': line
                })

            # Extract key concepts (longer sentences)
            if len(line) > 30:
                words = line.split()
                if len(words) > 5:
                    key_concepts.add(line.strip())

        return {
            'chapters': chapters,
            'key_concepts': list(key_concepts)
        }