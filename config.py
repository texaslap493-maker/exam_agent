"""
Configuration module for the Exam Generation Agent
"""
import os
from typing import Optional, Dict, Any

class Config:
    """Configuration settings for the exam generation system"""

    # API Configuration - SiliconFlow only
    SILICONFLOW_API_KEY: str = os.getenv("SILICONFLOW_API_KEY", "")

    # Application settings
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 7861
    SHARE_APP: bool = True

    # File settings
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    SUPPORTED_FORMATS: list = [".pdf"]

    # Question generation settings
    MAX_QUESTIONS_PER_TYPE: int = 10

    # Model configurations - SiliconFlow only
    MODEL_CONFIGS = {
        "siliconflow": {
            "provider": "硅基流动",
            "default_model": "Pro/MiniMaxAI/MiniMax-M2.5",  # 默认使用聊天模型
            "api_key_env": "SILICONFLOW_API_KEY",
            "base_url": "https://api.siliconflow.cn/v1"
        }
    }

    # Default settings
    DEFAULT_API_PROVIDER: str = "siliconflow"
    DEFAULT_MODEL: str = "Pro/deepseek-ai/DeepSeek-V3.2"  # 聊天模型

    @classmethod
    def get_api_provider(cls) -> str:
        """Get current API provider based on available keys"""
        if cls.SILICONFLOW_API_KEY:
            return "siliconflow"
        return ""

    @classmethod
    def validate_api_keys(cls) -> Dict[str, Any]:
        """Validate API keys and return status"""
        result = {
            "valid": False,
            "provider": None,
            "message": ""
        }

        # Check SiliconFlow
        if cls.SILICONFLOW_API_KEY:
            if cls.SILICONFLOW_API_KEY.startswith("sk-"):
                result["valid"] = True
                result["provider"] = "siliconflow"
                result["message"] = "✅ 硅基流动 API 密钥已就绪"
                return result

        result["message"] = "❌ 请设置 SILICONFLOW_API_KEY"
        return result

    @classmethod
    def get_available_providers(cls) -> Dict[str, str]:
        """Get list of available API providers"""
        providers = {}
        for key, config in cls.MODEL_CONFIGS.items():
            env_key = config["api_key_env"]
            if os.getenv(env_key):
                providers[key] = config["provider"]
        return providers

    @classmethod
    def get_model_list(cls, provider: str = None) -> list:
        """Get available models for a provider"""
        if not provider:
            provider = cls.get_api_provider()

        if provider == "siliconflow":
            return [
                "Pro/deepseek-ai/DeepSeek-V3.2",
                "Pro/moonshotai/Kimi-K2.5",
                "Pro/zai-org/GLM-4.7",
                "Pro/zai-org/GLM-5",
                "Pro/MiniMaxAI/MiniMax-M2.5",
                # BAAI/bge-m3 已移除 - 这是 embedding 模型，不是聊天模型
            ]
        return []

    @classmethod
    def get_error_message(cls) -> str:
        """Get appropriate error message"""
        validation = cls.validate_api_keys()
        if not validation["valid"]:
            return "请设置 SILICONFLOW_API_KEY"
        return ""