# rag.py
import os
import json
import pickle
import hashlib
import time
import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np
import requests
from pypdf import PdfReader
from tqdm import tqdm

# ========== 配置部分（也可从 config.py 读取）==========
DEFAULT_CHUNK_SIZE = 512          # 每个 chunk 的最大字符数（汉字）
DEFAULT_CHUNK_OVERLAP = 50        # 相邻 chunk 重叠字符数
DEFAULT_TOP_K = 10                # 检索返回的最相关 chunk 数量
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
CACHE_DIR = ".rag_cache"          # 缓存目录
os.makedirs(CACHE_DIR, exist_ok=True)

class PDFParser:
    """从 PDF 提取文本，保留页码信息"""
    
    @staticmethod
    def extract_text(pdf_path: str) -> List[Dict[str, Any]]:
        """
        返回: [{"page": 1, "text": "..."}, ...]
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")
        
        reader = PdfReader(pdf_path)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"page": i, "text": text.strip()})
            else:
                print(f"警告: 第 {i} 页提取内容为空，已跳过")
        return pages
    
class Chunker:
    @staticmethod
    def chunk_text(pages: List[Dict[str, Any]], 
                   chunk_size: int = DEFAULT_CHUNK_SIZE,
                   overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[Dict[str, Any]]:
        """
        输入: pages (每页有 text 和 page)
        输出: [{"text": "...", "start_page": int, "end_page": int, "chunk_id": int}, ...]
        """
        # 先将所有页面拼接成一个大字符串，记录每个字符来自哪一页（用于边界合并）
        full_text = ""
        page_boundaries = []  # (累计字符索引, 页码)
        for page in pages:
            start_idx = len(full_text)
            full_text += page["text"] + "\n"
            end_idx = len(full_text)
            page_boundaries.append((start_idx, end_idx, page["page"]))
        
        chunks = []
        chunk_id = 0
        start = 0
        text_len = len(full_text)
        
        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk_text = full_text[start:end].strip()
            
            # 跳过空白 chunk
            if not chunk_text:
                next_start = end - overlap
                if next_start <= start:
                    next_start = start + 1
                start = next_start
                continue
            
            # 确定 chunk 覆盖的页码范围
            start_page = None
            end_page = None
            for (s, e, p) in page_boundaries:
                if start < e and end > s:
                    if start_page is None:
                        start_page = p
                    end_page = p  # 持续更新到最后一个重叠的页码
            if start_page is None:
                start_page = pages[0]["page"]
            if end_page is None:
                end_page = pages[-1]["page"]
            
            chunks.append({
                "text": chunk_text,
                "start_page": start_page,
                "end_page": end_page,
                "chunk_id": chunk_id
            })
            chunk_id += 1
            
            # 下一次开始位置 = end - overlap
            next_start = end - overlap
            # 防止死循环：确保每次至少前进 1 个字符
            if next_start <= start:
                next_start = start + 1
            start = next_start
            
            # 如果已经到达或超过文本末尾，退出
            if start >= text_len:
                break
        
        return chunks

class SiliconFlowEmbedder:
    def __init__(self, api_key: str, model: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 32):
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.base_url = "https://api.siliconflow.cn/v1/embeddings"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """逐条获取向量（SiliconFlow input 只支持单个字符串）"""
        # 在开始前过滤掉所有空文本
        filtered_texts = [text.strip() for text in texts if text and text.strip() != ""]
        
        if len(filtered_texts) < len(texts):
            print(f"  警告: 过滤掉 {len(texts) - len(filtered_texts)} 个空文本")
        
        if not filtered_texts:
            print("  警告: 所有文本都为空，返回空列表")
            return []
        
        all_embeddings = []
        for i, text in enumerate(filtered_texts):
            if (i + 1) % 10 == 0 or i == len(filtered_texts) - 1:
                print(f"  向量化进度: {i+1}/{len(filtered_texts)}")
            embedding = self._embed_single(text)
            all_embeddings.append(embedding)
        return all_embeddings
    
    def _embed_single(self, text: str) -> List[float]:
        """单条文本请求，带指数退避重试"""
        # 确保文本不为空
        text_stripped = text.strip() if text else ""
        if not text_stripped:
            raise ValueError(f"文本不能为空，收到的文本: '{text}'")
        
        payload = {
            "model": self.model,
            "input": text_stripped
        }
        retries = 0
        max_retries = 3
        while retries < max_retries:
            try:
                resp = requests.post(self.base_url, headers=self.headers, json=payload, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["data"][0]["embedding"]
                elif resp.status_code == 429:
                    wait = 2 ** retries
                    print(f"API 限流，等待 {wait} 秒后重试...")
                    time.sleep(wait)
                    retries += 1
                else:
                    # 打印详细错误信息
                    print(f"API 返回错误 {resp.status_code}")
                    print(f"请求 payload: {payload}")
                    print(f"响应内容: {resp.text}")
                    resp.raise_for_status()
            except requests.exceptions.HTTPError as e:
                print(f"HTTP 错误: {e}")
                print(f"文本长度: {len(text)} 字符")
                print(f"文本前100字符: {text[:100]}")
                retries += 1
                if retries < max_retries:
                    time.sleep(2 ** retries)
            except Exception as e:
                print(f"请求失败: {e}")
                retries += 1
                if retries < max_retries:
                    time.sleep(2 ** retries)
        raise Exception(f"Embedding 请求失败，已重试 {max_retries} 次")

    # 保留旧方法名兼容性
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_single(t) for t in texts]

class VectorIndex:
    def __init__(self):
        self.vectors: Optional[np.ndarray] = None   # (N, dim)
        self.metadata: List[Dict] = []              # 与 vectors 一一对应
    
    def build(self, chunks: List[Dict], embedder: SiliconFlowEmbedder):
        """从 chunks 构建索引"""
        # 过滤掉空文本的 chunks
        valid_chunks = [c for c in chunks if c["text"].strip() != ""]
        if len(valid_chunks) < len(chunks):
            print(f"警告: 过滤掉 {len(chunks) - len(valid_chunks)} 个空文本块")
        
        texts = [c["text"] for c in valid_chunks]
        print(f"正在向量化 {len(texts)} 个文本块...")
        vectors = embedder.embed(texts)
        self.vectors = np.array(vectors, dtype=np.float32)
        self.metadata = valid_chunks
        print("向量化完成")
    
    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'vectors': self.vectors,
                'metadata': self.metadata
            }, f)
    
    def load(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.vectors = data['vectors']
        self.metadata = data['metadata']
    
    def similarity_search(self, query_vec: List[float], top_k: int = DEFAULT_TOP_K) -> List[Tuple[Dict, float]]:
        """返回 (metadata, similarity) 列表，按相似度降序"""
        query = np.array(query_vec, dtype=np.float32)
        # 余弦相似度 = dot / (norm(q)*norm(v))
        norms = np.linalg.norm(self.vectors, axis=1)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            similarities = np.zeros(len(self.vectors))
        else:
            dot = np.dot(self.vectors, query)
            similarities = dot / (norms * query_norm)
        # 获取 top_k 索引
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = []
        for idx in top_indices:
            results.append((self.metadata[idx], float(similarities[idx])))
        return results

class Retriever:
    def __init__(self, index: VectorIndex, embedder: SiliconFlowEmbedder):
        self.index = index
        self.embedder = embedder
    
    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K, max_chars: int = 8000) -> str:
        """返回检索并合并后的文本"""
        # 1. 将查询向量化
        query_vec = self.embedder.embed([query])[0]
        # 2. 检索 top_k
        raw_results = self.index.similarity_search(query_vec, top_k)
        # 3. 合并相邻页码的 chunks
        merged = self._merge_adjacent_chunks(raw_results)
        # 4. 拼接文本，限制总长度
        final_text = "\n\n".join([item["text"] for item, _ in merged])
        if len(final_text) > max_chars:
            final_text = final_text[:max_chars]
            # 尽量在最后一个完整句子处截断（简单实现：找最近的句号）
            last_period = final_text.rfind('。')
            if last_period > max_chars * 0.8:
                final_text = final_text[:last_period+1]
        return final_text
    
    def _merge_adjacent_chunks(self, results: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """合并页码连续或重叠的 chunk，保留最高相似度"""
        if not results:
            return []
        # 按 start_page 排序
        sorted_res = sorted(results, key=lambda x: x[0]['start_page'])
        merged = []
        current = sorted_res[0]
        for next_item in sorted_res[1:]:
            if next_item[0]['start_page'] <= current[0]['end_page'] + 1:
                # 合并：文本拼接，页码范围扩展，相似度取最大值
                current[0]['text'] += "\n" + next_item[0]['text']
                current[0]['end_page'] = max(current[0]['end_page'], next_item[0]['end_page'])
                current = (current[0], max(current[1], next_item[1]))
            else:
                merged.append(current)
                current = next_item
        merged.append(current)
        return merged

class RAGSystem:
    def __init__(self, api_key: str, pdf_path: str, 
                 chunk_size: int = DEFAULT_CHUNK_SIZE,
                 overlap: int = DEFAULT_CHUNK_OVERLAP,
                 embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        self.pdf_path = pdf_path
        
        # 使用 PDF 文件名（而非完整路径）生成缓存 key，避免临时路径问题
        pdf_basename = os.path.basename(pdf_path)
        # 同时考虑文件大小，确保不同内容的同名文件不会共享缓存
        try:
            pdf_size = os.path.getsize(pdf_path)
            cache_key_str = f"{pdf_basename}_{pdf_size}"
        except:
            cache_key_str = pdf_basename
        
        self.cache_key = hashlib.md5(cache_key_str.encode()).hexdigest()
        self.cache_file = os.path.join(CACHE_DIR, f"{self.cache_key}.index")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedder = SiliconFlowEmbedder(api_key, model=embedding_model)
        self.index = VectorIndex()
        self.retriever = None
        
        print(f"[RAG] PDF: {pdf_basename}")
        print(f"[RAG] 缓存文件: {self.cache_file}")
    
    def load_or_build_index(self) -> bool:
        """返回 True 表示成功加载或构建索引，False 表示失败（应回退）"""
        # 检查 PDF 文件是否存在
        if not os.path.exists(self.pdf_path):
            print(f"[RAG] 错误: PDF 文件不存在: {self.pdf_path}")
            return False
        
        # 获取 PDF 修改时间
        pdf_mtime = os.path.getmtime(self.pdf_path)
        print(f"[RAG] PDF 修改时间: {pdf_mtime}")
        
        # 检查缓存是否有效（基于 PDF 修改时间）
        cache_valid = False
        if os.path.exists(self.cache_file):
            cache_mtime = os.path.getmtime(self.cache_file)
            print(f"[RAG] 缓存文件存在，修改时间: {cache_mtime}")
            
            # 缓存文件必须比 PDF 文件新
            if cache_mtime > pdf_mtime:
                print(f"[RAG] 缓存有效，尝试加载...")
                try:
                    self.index.load(self.cache_file)
                    
                    # 验证加载的数据
                    if self.index.vectors is not None and len(self.index.metadata) > 0:
                        cache_valid = True
                        print(f"[RAG] ✅ 从缓存加载索引成功！共 {len(self.index.metadata)} 个文本块")
                    else:
                        print(f"[RAG] ⚠️  缓存数据为空，需要重新构建")
                        cache_valid = False
                        
                except Exception as e:
                    print(f"[RAG] ⚠️  缓存加载失败: {e}")
                    print(f"[RAG] 删除损坏的缓存文件...")
                    try:
                        os.remove(self.cache_file)
                        print(f"[RAG] 已删除损坏的缓存文件")
                    except Exception as remove_error:
                        print(f"[RAG] 删除缓存文件失败: {remove_error}")
                    cache_valid = False
            else:
                print(f"[RAG] 缓存已过期（PDF 文件已更新），需要重新构建")
        else:
            print(f"[RAG] 缓存文件不存在，需要构建新索引")
        
        # 如果缓存无效，重新构建索引
        if not cache_valid:
            print("[RAG] 开始构建新的向量索引...")
            try:
                # 1. 提取 PDF 文本
                print("[RAG] 步骤 1/3: 提取 PDF 文本...")
                pages = PDFParser.extract_text(self.pdf_path)
                print(f"[RAG] 提取了 {len(pages)} 页内容")
                
                # 2. 切分文本块
                print("[RAG] 步骤 2/3: 切分文本块...")
                chunks = Chunker.chunk_text(pages, self.chunk_size, self.overlap)
                print(f"[RAG] 共切分为 {len(chunks)} 个文本块")
                
                # 3. 向量化并构建索引
                print("[RAG] 步骤 3/3: 向量化文本块（这可能需要一些时间）...")
                self.index.build(chunks, self.embedder)
                
                # 4. 保存缓存
                print(f"[RAG] 保存索引到缓存文件: {self.cache_file}")
                self.index.save(self.cache_file)
                print("[RAG] ✅ 索引构建完成并保存到缓存")
                
            except Exception as e:
                print(f"[RAG] ❌ 索引构建失败: {e}")
                import traceback
                traceback.print_exc()
                return False
        
        # 创建检索器
        self.retriever = Retriever(self.index, self.embedder)
        print(f"[RAG] 检索器已就绪")
        return True
    
    def retrieve_context(self, query: str, top_k: int = DEFAULT_TOP_K) -> str:
        if not self.retriever:
            return ""
        return self.retriever.retrieve(query, top_k)

