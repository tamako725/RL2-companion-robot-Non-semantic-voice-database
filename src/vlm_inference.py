"""
VLM Inference Module - Supports QwenAPI and vLLM with token statistics
"""
import json
import requests
import tiktoken
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
import dashscope
from openai import OpenAI

def count_tokens(text: str, model_name: str = "gpt-3.5-turbo") -> int:
    """
    Calculate token count for given text using appropriate tokenizer
    """
    try:
        if "qwen" in model_name.lower():
            encoding = tiktoken.get_encoding("cl100k_base")
        elif "gpt" in model_name.lower():
            encoding = tiktoken.encoding_for_model(model_name)
        else:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        chinese_chars = len([c for c in text if ord(c) > 127])
        english_chars = len(text) - chinese_chars
        return int(chinese_chars / 1.5 + english_chars / 4)

def estimate_image_tokens(num_images: int, image_size: str = "1024x1024") -> int:
    """
    Estimate image token usage based on resolution
    """
    size_token_map = {
        "512x512": 85,
        "1024x1024": 170,
        "2048x2048": 340
    }
    base_tokens = size_token_map.get(image_size, 170)
    return num_images * base_tokens

class VLMInferenceBase(ABC):
    """Base class for VLM inference engines"""

    def __init__(self):
        self.token_stats = {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_image_tokens": 0,
            "api_calls": 0
        }

    @abstractmethod
    def infer(self, system_prompt: str, user_prompt: str, images: List[str]) -> Dict[str, Any]:
        """Run inference"""
        pass

    def get_token_stats(self) -> Dict[str, int]:
        """Return token usage statistics"""
        return self.token_stats.copy()

    def reset_token_stats(self):
        """Reset token statistics"""
        self.token_stats = {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_image_tokens": 0,
            "api_calls": 0
        }

    def _remove_json_comments(self, json_text: str) -> str:
        """
        Remove // comments from JSON text
        """
        import re
        lines = json_text.split('\n')
        cleaned_lines = []

        for line in lines:
            comment_pos = -1
            in_string = False
            escaped = False

            for i, char in enumerate(line):
                if escaped:
                    escaped = False
                    continue
                if char == '\\':
                    escaped = True
                    continue
                if char == '"' and not escaped:
                    in_string = not in_string
                    continue
                if not in_string and char == '/' and i + 1 < len(line) and line[i + 1] == '/':
                    comment_pos = i
                    break

            if comment_pos >= 0:
                cleaned_lines.append(line[:comment_pos].rstrip())
            else:
                cleaned_lines.append(line)

        return '\n'.join(cleaned_lines)

class QwenAPIInference(VLMInferenceBase):
    """Qwen API Inference Engine"""

    def __init__(self, api_key: str, model: str = "qwen-vl-plus"):
        super().__init__()
        self.api_key = api_key
        self.model = model
        dashscope.api_key = api_key

    def infer(self, system_prompt: str, user_prompt: str, images: List[str]) -> Dict[str, Any]:
        """
        Perform inference with Qwen API
        """
        try:
            input_text_tokens = count_tokens(system_prompt + user_prompt, self.model)
            image_tokens = estimate_image_tokens(len(images))

            content = [{"text": user_prompt}]
            for img in images:
                content.append({"image": img})

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content}
            ]

            response = dashscope.MultiModalConversation.call(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=2000,
                response_format={'type': 'json_object'}
            )

            if response.status_code == 200:
                result_text = response.output.choices[0].message.content
                output_tokens = count_tokens(str(result_text), self.model)

                self.token_stats["total_input_tokens"] += input_text_tokens
                self.token_stats["total_output_tokens"] += output_tokens
                self.token_stats["total_image_tokens"] += image_tokens
                self.token_stats["api_calls"] += 1

                result = self._parse_response(result_text)
                result["token_usage"] = {
                    "input_tokens": input_text_tokens,
                    "output_tokens": output_tokens,
                    "image_tokens": image_tokens,
                    "total_tokens": input_text_tokens + output_tokens + image_tokens
                }
                return result
            else:
                raise Exception(f"API Error: {response.message}")

        except Exception as e:
            self.token_stats["api_calls"] += 1
            return {
                "error": str(e),
                "behavior_coding": {},
                "frame_by_frame_notes": [],
                "token_usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "image_tokens": 0,
                    "total_tokens": 0
                }
            }

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse JSON response from model output
        """
        try:
            if isinstance(response_text, list):
                response_text = response_text[0].get('text', str(response_text[0])) if response_text else ""
            elif not isinstance(response_text, str):
                response_text = str(response_text)

            response_text = response_text.replace('\\n', '\n').replace('\\"', '"').replace("\\'", "'")

            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                json_text = response_text[json_start:json_end].strip() if json_end != -1 else response_text[json_start:].strip()
            elif "{" in response_text and "}" in response_text:
                json_start = response_text.find("{")
                brace_count = 0
                json_end = json_start
                for i, c in enumerate(response_text[json_start:], json_start):
                    if c == '{':
                        brace_count += 1
                    elif c == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            json_end = i + 1
                            break
                json_text = response_text[json_start:json_end]
            else:
                return {
                    "behavior_coding": {},
                    "frame_by_frame_notes": [],
                    "raw_response": response_text
                }

            json_text = self._remove_json_comments(json_text).strip()
            if not json_text:
                raise ValueError("Empty JSON text")

            result = json.loads(json_text)
            result.setdefault("behavior_coding", {})
            result.setdefault("frame_by_frame_notes", [])
            return result

        except (json.JSONDecodeError, ValueError, TypeError) as e:
            return {
                "behavior_coding": {},
                "frame_by_frame_notes": [],
                "parse_error": str(e),
                "raw_response": response_text
            }

class VLLMInference(VLMInferenceBase):
    """vLLM Inference Engine"""

    def __init__(self, base_url: str, model: str):
        super().__init__()
        self.base_url = base_url
        self.model = model
        self.client = OpenAI(api_key="dummy", base_url=base_url)

    def infer(self, system_prompt: str, user_prompt: str, images: List[str]) -> Dict[str, Any]:
        """
        Perform inference using vLLM backend
        """
        try:
            input_text_tokens = count_tokens(system_prompt + user_prompt, self.model)
            image_tokens = estimate_image_tokens(len(images))

            content = [{"type": "text", "text": user_prompt}]
            for img in images:
                content.append({"type": "image_url", "image_url": {"url": img}})

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content}
            ]

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=2000
            )

            result_text = response.choices[0].message.content

            if hasattr(response, 'usage') and response.usage:
                output_tokens = response.usage.completion_tokens or count_tokens(result_text, self.model)
                actual_input_tokens = response.usage.prompt_tokens or input_text_tokens
            else:
                output_tokens = count_tokens(result_text, self.model)
                actual_input_tokens = input_text_tokens

            self.token_stats["total_input_tokens"] += actual_input_tokens
            self.token_stats["total_output_tokens"] += output_tokens
            self.token_stats["total_image_tokens"] += image_tokens
            self.token_stats["api_calls"] += 1

            result = self._parse_response(result_text)
            result["token_usage"] = {
                "input_tokens": actual_input_tokens,
                "output_tokens": output_tokens,
                "image_tokens": image_tokens,
                "total_tokens": actual_input_tokens + output_tokens + image_tokens
            }

            return result

        except Exception as e:
            self.token_stats["api_calls"] += 1
            return {
                "error": str(e),
                "behavior_coding": {},
                "frame_by_frame_notes": [],
                "token_usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "image_tokens": 0,
                    "total_tokens": 0
                }
            }

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON content from vLLM output"""
        # Reuse Qwen parser for consistency
        return QwenAPIInference._parse_response(self, response_text)

class VLMInferenceManager:
    """VLM Inference Manager with model fallback support"""

    def __init__(self, inference_config):
        self.config = inference_config
        self.inference_engines = self._create_inference_engines()
        self.current_engine_index = 0

    def _create_inference_engines(self) -> List[VLMInferenceBase]:
        """Instantiate multiple inference engines based on config"""
        engines = []
        
        if self.config.mode == "qwen_api":
            # Get API key(s)
            api_keys = []
            if hasattr(self.config, 'qwen_api_keys') and self.config.qwen_api_keys:
                api_keys = self.config.qwen_api_keys
            elif self.config.qwen_api_key:
                api_keys = [self.config.qwen_api_key]
            else:
                raise ValueError("Qwen API key is required")
            
            # Get models(s)
            models = []
            if hasattr(self.config, 'qwen_models') and self.config.qwen_models:
                models = self.config.qwen_models
            else:
                models = [self.config.qwen_model]
            
            # Create engines for each combination
            for api_key in api_keys:
                for model in models:
                    engines.append(QwenAPIInference(api_key, model))
        elif self.config.mode == "vllm":
            engines.append(VLLMInference(self.config.vllm_base_url, self.config.vllm_model))
        else:
            raise ValueError(f"Unsupported inference mode: {self.config.mode}")
        
        return engines

    def infer(self, system_prompt: str, user_prompt: str, images: List[str]) -> Dict[str, Any]:
        """Run inference with automatic model fallback"""
        for i in range(len(self.inference_engines)):
            engine = self.inference_engines[self.current_engine_index]
            try:
                result = engine.infer(system_prompt, user_prompt, images)
                if "error" not in result or not result["error"]:
                    return result
                else:
                    # Check if error is quota-related
                    error_msg = str(result["error"])
                    if any(keyword in error_msg for keyword in ["quota", "limit", "rate", "exceed"]):
                        print(f"Model {self.current_engine_index} reached quota limit, switching to next model...")
                        self.current_engine_index = (self.current_engine_index + 1) % len(self.inference_engines)
                    else:
                        # Other error, return it
                        return result
            except Exception as e:
                print(f"Error with model {self.current_engine_index}: {str(e)}")
                self.current_engine_index = (self.current_engine_index + 1) % len(self.inference_engines)
        
        # All models failed
        return {
            "error": "All models failed to respond",
            "behavior_coding": {},
            "frame_by_frame_notes": [],
            "token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "image_tokens": 0,
                "total_tokens": 0
            }
        }

    @property
    def inference_engine(self):
        """Return current inference engine"""
        return self.inference_engines[self.current_engine_index]
